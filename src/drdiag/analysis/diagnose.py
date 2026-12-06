"""Per-fall diagnosis: replay each saved fall with the policy's estimate corrected (docs/03 §6;
labels CLAUDE.md §5).

Inputs are what M3 and the probe run wrote:
  <eval_dir>/falls.parquet, states/*.pkl   fall States, Δ before each fall, collected by
                                           `drdiag.analysis.evaluate` with `replay.Stepper`
  <probe_dir>/probes.npz                   per-layer linear probes in raw activation units
  <probe_dir>/activations.npz (optional)   training-like activations, for the OOD distance

For every saved State file (one batch, one Δ) the whole batch is replayed — a replay is only
bitwise identical with the batch shape it was recorded with — under each condition below, with the
patch switched on only in the envs whose fall is diagnosed. Every condition runs the same compiled
step (`replay.Stepper` patch slots), so patched and unpatched replays differ only in slot data
(06 Q25).

  none        unpatched; must fall at exactly the recorded step (else INVALID — stop)
  A           per layer: every step, move the activation along the probe direction until the probe
              reads the true value θ (Variant A)
  random      per layer, K unit random directions moved by the same amount every step (06 Q13); on a
              1-d layer (an explicit estimate, RMA "z") K random estimates from the training range
  clamp       per layer, beyond-range falls only: probe reading set to the nearest end of the
              training range

A replay runs Δ + `extra_s` seconds; a patched fall "survives" if it does not fall in that time.
Still to come (docs/03 §6, steps 2, 4, 6): privileged teacher (UNRECOVERABLE), Variant B donor
patch, whole-layer patch — the slots already support B (target = donor reading) and whole-layer
(donor activation); they need donor episodes (06 Q19) and a teacher (06 Q14).

Outputs one row per (fall, Δ, condition, layer, direction) — `outcomes` — and `label` turns those
into one row per (fall, Δ) at a chosen layer, so labels can change without re-simulation.
"""

import dataclasses
import functools
import time
from pathlib import Path
from typing import Mapping, Sequence

import jax
import jax.numpy as jp
import numpy as np
import pandas as pd

from drdiag import provenance, xla_flags
from drdiag.analysis import patching, replay
from drdiag.analysis import record as record_mod
from drdiag.analysis.probes import Probe
from drdiag.envs import state_io
from drdiag.policies import mlp_history


@dataclasses.dataclass(frozen=True)
class Settings:
    layers: tuple[str, ...] = ("input", "h0", "h1", "h2")
    n_random: int = 5
    extra_s: float = 2.0  # replay this long past the recorded fall time
    deltas_s: tuple[float, ...] | None = None  # None: every Δ in the falls table
    regions: tuple[str, ...] = ("rare", "hole", "beyond", "common")
    random_seed: int = 17
    direction: str = "probe"  # "probe": Variant A along w/‖w‖; "meandiff": along β, shift (θ − reading)·β


class OODScorer:
    """Mahalanobis distance of an activation from training-like activations, per layer (CLAUDE.md §5:
    flag OOD patches). Fitted on in-range rows of a probe run's activation dataset; covariance with
    Ledoit–Wolf shrinkage (the stacked-history input layer is nearly singular)."""

    def __init__(self, acts: Mapping[str, np.ndarray], layers: Sequence[str]):
        from sklearn.covariance import LedoitWolf

        self.params, self.p99 = {}, {}
        for l in layers:
            x = np.asarray(acts[l], np.float64)
            lw = LedoitWolf().fit(x)
            prec = lw.precision_
            d = x - lw.location_
            self.p99[l] = float(np.percentile(np.sqrt(np.einsum("ij,jk,ik->i", d, prec, d)), 99))
            self.params[l] = (jp.asarray(lw.location_, jp.float32), jp.asarray(prec, jp.float32))

    @classmethod
    def from_dataset(cls, path: str | Path, layers: Sequence[str]) -> "OODScorer":
        ds = record_mod.ActivationDataset.load(path)
        keep = ds.meta["region"].to_numpy() != "beyond"
        return cls({l: ds.acts[l][keep] for l in layers}, layers)


@jax.jit
def _measure(acts, idx, readers, ood):
    """Probe readings and OOD distances for the diagnosed envs. A separate program: reads the
    Stepper's outputs, never feeds back into the simulation."""
    out = {}
    for l, (w, b) in readers.items():
        out[f"read/{l}"] = acts[l][idx] @ w + b
    for l, (m, prec) in ood.items():
        x = acts[l][idx] - m
        out[f"mahal/{l}"] = jp.sqrt(jp.maximum(jp.sum((x @ prec) * x, axis=-1), 0.0))
    return out


def _replay(stepper, state, patch, steps, idx_dev, readers, ood):
    dones, meas = [], []
    s = state
    for _ in range(steps):
        s, out = stepper.step(s, patch)
        dones.append(out["done"][idx_dev])
        meas.append(_measure(out["acts"], idx_dev, readers, ood))
    done = np.asarray(jp.stack(dones))  # (T, n)
    meas = {k: np.asarray(jp.stack([m[k] for m in meas])) for k in meas[0]} if meas else {}
    return done, meas


def _summaries(done, meas, n_window):
    """Per env: fall index (−1 = survived), and readings / distances averaged while up."""
    first = replay.first_done(done)
    t = np.arange(done.shape[0])[:, None]
    alive = t <= np.where(first >= 0, first, done.shape[0])[None, :]  # obs at t was seen before the fall
    window = alive & (t < n_window)
    cols = {}
    for k, v in meas.items():
        cols[f"{k}"] = np.where(alive.any(0), (v * alive).sum(0) / np.maximum(alive.sum(0), 1), np.nan)
        cols[f"{k}@window"] = np.where(window.any(0), (v * window).sum(0) / np.maximum(window.sum(0), 1), np.nan)
    return first, cols


def diagnose(
    env,
    networks,
    params,
    record: dict,
    eval_dir: str | Path,
    probes_by_layer: Mapping[str, Probe],
    settings: Settings = Settings(),
    ood: OODScorer | None = None,
    allow_other_device: bool = False,
    meandiff: Mapping[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Replays every diagnosed fall under every condition. Returns the outcomes table.

    settings.direction = "meandiff" moves each layer along its mean-difference direction β
    (`meandiff[layer]`, patching.mean_difference_direction) instead of the probe direction: the
    estimate is set to θ by a shift of (θ − reading)·β, where it would move if the property changed
    from the probe's reading to θ. Random controls and the clamp use the same step size."""
    if settings.direction not in ("probe", "meandiff"):
        raise ValueError(f"direction must be 'probe' or 'meandiff', got {settings.direction!r}")
    if settings.direction == "meandiff" and (meandiff is None or set(settings.layers) - set(meandiff)):
        raise ValueError("direction 'meandiff' needs β for every diagnosed layer")
    eval_dir = Path(eval_dir)
    falls = pd.read_parquet(eval_dir / "falls.parquet")
    falls = falls[falls["has_state"] & falls["region"].isin(settings.regions)]
    if settings.deltas_s is not None:
        falls = falls[np.isin(falls["delta_s"].round(6), np.round(settings.deltas_s, 6))]
    device = provenance.device_kind()
    collected_on = set(falls["device_kind"])
    if collected_on and collected_on != {device} and not allow_other_device:
        raise ValueError(f"falls were collected on {collected_on}, this is {device}: replays are only "
                         "bitwise on the GPU model they were collected on")
    missing = set(settings.layers) - set(probes_by_layer)
    if missing:
        raise ValueError(f"no probe for layers {sorted(missing)}")

    prop = record_mod.property_eval(record["run_cfg"], env)
    policy = mlp_history.make_inference_fn(networks)(params, deterministic=True)
    stepper = replay.Stepper(prop.venv, env.unwrapped, policy)
    dt = env.dt
    sampler = prop.sampler
    read_layers = tuple(l for l in networks.policy_network.layers if l in probes_by_layer)
    readers = {l: (jp.asarray(probes_by_layer[l].w, jp.float32), jp.float32(probes_by_layer[l].b)) for l in read_layers}
    ood_params = ood.params if ood is not None else {}
    commit = provenance.git_commit()

    rows = []
    t0 = time.monotonic()
    for state_file, g in falls.groupby("state_file", sort=True):
        state, extras, meta = state_io.load_state(eval_dir / state_file)
        if meta.get("stepper") != replay.STEPPER_VERSION:
            raise ValueError(f"{state_file} was collected with stepper {meta.get('stepper')!r}, this code replays with "
                             f"{replay.STEPPER_VERSION!r}: re-run the evaluation (scripts/m3_eval.py) to re-collect")
        if meta.get("xla_replay_flags") != xla_flags.active_replay_flags():
            raise ValueError(f"{state_file} was collected with XLA flags {meta.get('xla_replay_flags')}, this process has "
                             f"{xla_flags.active_replay_flags()}: a different program (06 Q27). Call "
                             "drdiag.xla_flags.set_replay_flags() before jax starts, and re-collect if needed")
        n = int(meta["replay_steps"])
        steps = n + int(round(settings.extra_s / dt))
        idx = g["env_index"].to_numpy(np.int64)
        theta = g["value"].to_numpy(np.float64)
        if not np.allclose(np.asarray(extras["value"])[idx], theta):
            raise ValueError(f"{state_file}: falls table and saved State disagree on the property values")
        num_envs = int(state.done.shape[0])
        mask = np.zeros(num_envs, bool)
        mask[idx] = True
        target = np.zeros(num_envs, np.float32)
        target[idx] = theta
        beyond = np.zeros(num_envs, bool)
        beyond[idx] = g["region"].to_numpy() == "beyond"
        clamp_target = np.clip(target, sampler.low, sampler.high)
        idx_dev = jp.asarray(idx)

        base = stepper.off(state)
        dims = stepper.layer_dims(state)
        conditions = [("none", "none", -1, base)]
        for l in settings.layers:
            w, b = probes_by_layer[l].w, probes_by_layer[l].b
            if settings.direction == "meandiff":
                beta = np.asarray(meandiff[l], np.float64)
                scale = float(np.linalg.norm(beta))
                u_dir = np.broadcast_to(beta / scale, (num_envs, dims[l]))
            else:
                scale, u_dir = None, None  # probe direction, step 1/‖w‖
            conditions.append(("A", l, -1, replay.set_reading(base, l, w, b, target, mask, u=u_dir, scale=scale)))
            if dims[l] == 1:
                # A scalar estimate (RMA "z"): the only directions are ±1, so a random direction would often
                # repeat A. The control is a random estimate instead: the reading set to a value drawn
                # uniformly from the training range, every step.
                rs = np.random.default_rng(settings.random_seed)
                for k in range(settings.n_random):
                    tk = target.copy()
                    tk[idx] = rs.uniform(sampler.low, sampler.high, len(idx))
                    conditions.append(("random", l, k, replay.set_reading(base, l, w, b, tk, mask, u=u_dir,
                                                                          scale=scale)))
                if beyond.any():
                    conditions.append(("clamp", l, -1, replay.set_reading(base, l, w, b, clamp_target, beyond,
                                                                          u=u_dir, scale=scale)))
                continue
            for k, u in enumerate(patching.random_units(dims[l], settings.n_random, seed=settings.random_seed)):
                if scale is None:
                    conditions.append(("random", l, k, replay.set_reading(base, l, w, b, target, mask, u=u)))
                else:
                    conditions.append(("random", l, k, replay.set_reading(base, l, w, b, target, mask, u=u,
                                                                          scale=scale)))
            if beyond.any():
                conditions.append(("clamp", l, -1, replay.set_reading(base, l, w, b, clamp_target, beyond,
                                                                      u=u_dir, scale=scale)))

        info = g[["run_id", "property", "value", "region", "episode", "batch", "env_index", "fall_time_s",
                  "delta_s", "save_index", "state_file"]].reset_index(drop=True)
        for cond, layer, k, patch in conditions:
            done, meas = _replay(stepper, state, patch, steps, idx_dev, readers, ood_params)
            first, cols = _summaries(done, meas, n)
            applies = beyond[idx] if cond == "clamp" else np.ones(len(idx), bool)
            df = info.copy()
            df["condition"], df["layer"], df["k"] = cond, layer, k
            df["direction"] = settings.direction
            df["applied"] = applies
            df["fell"] = first >= 0
            df["replay_fall_index"] = first
            df["survived_s"] = np.where(first >= 0, (first + 1) * dt, steps * dt)
            df["horizon_s"] = steps * dt
            df["time_gained_s"] = df["survived_s"] - n * dt
            df["reproduced"] = first == n - 1
            for c, v in cols.items():
                df[c] = v
            rows.append(df[df["applied"]].drop(columns="applied"))
        print(f"{state_file}: {len(idx)} falls × {len(conditions)} conditions, {steps} steps "
              f"({time.monotonic() - t0:.0f} s)")

    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    out["device_kind"], out["git_commit"] = device, commit
    if ood is not None:
        for l, p in ood.p99.items():
            out[f"mahal_p99/{l}"] = p
    return out


def label(outcomes: pd.DataFrame, layer: str, max_random_saves: int = 1) -> pd.DataFrame:
    """One row per (fall, Δ): the label at `layer` (the decisive layer L*, or each layer in turn).

    Provisional labels until the teacher, Variant B and the whole-layer patch exist (docs/03 §6):
      INVALID            unpatched replay did not fall at the recorded step (determinism bug)
      MISJUDGMENT        A survives and at most `max_random_saves` of the random directions do (Q13)
      NONSPECIFIC        A (or, beyond range, the clamp) survives but more random directions do too:
                         an unrelated nudge of the same size saves it
      SAVED_BY_CLAMPING  beyond range: A fails, clamp to the range end survives, ≤ `max_random_saves`
                         random directions do (same control as A)
      A_FAILS            A fails — candidate MISRESPONSE / UNRECOVERABLE, pending teacher, B, whole-layer
    """
    key = ["run_id", "episode", "delta_s"]
    none = outcomes[outcomes.condition == "none"].set_index(key)
    at = outcomes[outcomes.layer == layer]
    a = at[at.condition == "A"].set_index(key)
    rnd = at[at.condition == "random"].groupby(key)["fell"].agg(random_saves=lambda f: int((~f).sum()), random_n="size")
    clamp = at[at.condition == "clamp"].set_index(key)["fell"]

    df = none[["property", "value", "region", "fall_time_s", "state_file", "reproduced"]].copy()
    df["layer"] = layer
    df["A_survived"] = ~a["fell"].reindex(df.index).astype(bool)
    df["A_time_gained_s"] = a["time_gained_s"].reindex(df.index)
    df = df.join(rnd)
    df["clamp_survived"] = (~clamp.reindex(df.index).astype("boolean")).astype("boolean")
    # Pre-patch reading of the layer's probe over the Δ window, and the unpatched OOD distance.
    if f"read/{layer}@window" in none.columns:
        df["pre_read"] = none[f"read/{layer}@window"]
    if f"mahal/{layer}" in none.columns:
        df["pre_mahal"] = none[f"mahal/{layer}"]
    if f"mahal/{layer}" in a.columns:
        df["A_mahal"] = a[f"mahal/{layer}"].reindex(df.index)
    if f"read/{layer}@window" in none.columns:
        df["pre_read_error"] = none[f"read/{layer}@window"] - df["value"]

    lab = np.full(len(df), "A_FAILS", dtype=object)
    saved = df["A_survived"].to_numpy(bool)
    specific = df["random_saves"].fillna(0).to_numpy() <= max_random_saves
    lab[saved & specific] = "MISJUDGMENT"
    lab[saved & ~specific] = "NONSPECIFIC"
    clamp_ok = df["clamp_survived"].fillna(False).to_numpy(bool)
    clamped = ~saved & (df["region"].to_numpy() == "beyond") & clamp_ok
    lab[clamped & specific] = "SAVED_BY_CLAMPING"
    lab[clamped & ~specific] = "NONSPECIFIC"
    lab[~df["reproduced"].to_numpy(bool)] = "INVALID"
    df["label"] = lab
    return df.reset_index()


def label_shares(labels: pd.DataFrame) -> pd.DataFrame:
    """Share of each label per (layer, region, Δ), with counts."""
    g = labels.groupby(["layer", "region", "delta_s"])["label"]
    shares = g.value_counts(normalize=True).unstack(fill_value=0.0).round(3)
    shares.insert(0, "falls", g.size())
    return shares.reset_index()


def paired_saves(outcomes: pd.DataFrame, max_random_saves: int = 1, n_boot: int = 2000,
                 n_perm: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Population test of A against its matched random directions (06 Q28 (b)), per (layer, region, Δ).

    Per fall i: a_i = 1 if A saves it, r_i = share of its K random directions that save it. Reports the
    A and random save rates, their paired difference mean(a_i − r_i) with a 95% bootstrap interval over
    falls, and a permutation p-value under exchangeability (A is just another direction: in each fall
    one of the K + 1 directions is relabelled "A" at random; one-sided, A saves more). Also the
    per-fall MISJUDGMENT share next to the share expected by chance under the same null: a fall with s
    of K + 1 directions saving is labelled MISJUDGMENT with probability (s / (K + 1))·[s − 1 ≤ max].
    Only reproduced falls; layers with no random rows are skipped.
    """
    key = ["run_id", "episode", "delta_s"]
    none = outcomes[(outcomes.condition == "none") & outcomes["reproduced"]].set_index(key)
    rng = np.random.default_rng(seed)
    rows = []
    for layer in sorted(set(outcomes.layer) - {"none"}):
        at = outcomes[outcomes.layer == layer]
        rnd = at[at.condition == "random"]
        if rnd.empty:
            continue
        saves = (~rnd.pivot_table(index=key, columns="k", values="fell", aggfunc="first").astype(bool)).astype(float)
        a = (~at[at.condition == "A"].set_index(key)["fell"].astype(bool)).astype(float)
        both = none.index.intersection(saves.index).intersection(a.index)
        for (region, delta), g in none.loc[both].groupby(["region", "delta_s"]):
            x = np.column_stack([a.loc[g.index].to_numpy(), saves.loc[g.index].to_numpy()])  # (n, K + 1), A first
            n, k1 = x.shape
            d = x[:, 0] - x[:, 1:].mean(1)
            boot = d[rng.integers(0, n, (n_boot, n))].mean(1)
            s = x.sum(1)
            pick = x[np.arange(n), rng.integers(0, k1, (n_perm, n))]  # (n_perm, n)
            perm = (pick - (s - pick) / (k1 - 1)).mean(1)
            rows.append({
                "layer": layer, "region": region, "delta_s": delta, "falls": n, "n_random": k1 - 1,
                "A_save": x[:, 0].mean(), "random_save": x[:, 1:].mean(), "diff": d.mean(),
                "diff_lo": np.quantile(boot, 0.025), "diff_hi": np.quantile(boot, 0.975),
                "p_perm": float((1 + (perm >= d.mean() - 1e-12).sum()) / (1 + n_perm)),
                "misjudgment": float(((x[:, 0] == 1) & (x[:, 1:].sum(1) <= max_random_saves)).mean()),
                "misjudgment_chance": float((s / k1 * (s - 1 <= max_random_saves)).mean()),
            })
    return pd.DataFrame(rows)


def teacher_check(
    env,
    record: dict,
    eval_dir: str | Path,
    teacher_networks,
    teacher_params,
    teacher_record: dict,
    extra_s: float = 2.0,
    regions: Sequence[str] = ("rare", "hole", "beyond", "common"),
    deltas_s: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Privileged-teacher recoverability (CLAUDE.md §5 'UNRECOVERABLE at Δ'; docs/06 Q14, Q33): from each
    saved fall State of a run (any policy), the teacher of an RMA pair acts instead, knowing the true value.

    The teacher reads [newest actor-obs frame, true value]; the frame is taken from the saved State's own
    history (any history length; frames must have the teacher's frame size) and the value from
    `state.info`, so no re-collection is needed. Not bitwise-relevant: the teacher is a different
    program; only the start State matters. One row per (fall, Δ): teacher_fell, teacher_survived_s.
    A fall the teacher also cannot avoid from that State is UNRECOVERABLE at Δ for that teacher.
    """
    from drdiag.envs.go1 import PRIV_KEY

    eval_dir = Path(eval_dir)
    falls = pd.read_parquet(eval_dir / "falls.parquet")
    falls = falls[falls["has_state"] & falls["region"].isin(regions)]
    if deltas_s is not None:
        falls = falls[np.isin(falls["delta_s"].round(6), np.round(deltas_s, 6))]
    prop = record_mod.property_eval(record["run_cfg"], env)
    t_nf = teacher_record["run_cfg"]["ppo_overrides"]["network_factory"]
    if t_nf.get("policy_kind") != "rma_teacher":
        raise ValueError("teacher_check needs an RMA teacher run")
    frame = int(t_nf.get("frame_size", 45))
    t_hist = int(teacher_record["run_cfg"]["obs"]["history_len"])
    t_policy = mlp_history.make_inference_fn(teacher_networks)(teacher_params, deterministic=True)
    key = prop.key
    dt = env.dt

    def teacher_obs(s):
        last = s.obs["state"][..., -frame:]
        return {"state": jp.tile(last, (1, t_hist)), PRIV_KEY: s.info[key][:, None].astype(jp.float32),
                "privileged_state": s.obs["privileged_state"]}

    @functools.partial(jax.jit, static_argnums=1)
    def rollout(state, steps):
        def body(s, _):
            a, _ = t_policy(teacher_obs(s), jax.random.PRNGKey(0))
            s = prop.venv.step(s, a)
            return s, s.done.astype(bool)

        return jax.lax.scan(body, state, None, length=steps)[1]

    rows = []
    t0 = time.monotonic()
    for state_file, g in falls.groupby("state_file", sort=True):
        state, extras, meta = state_io.load_state(eval_dir / state_file)
        n = int(meta["replay_steps"])
        steps = n + int(round(extra_s / dt))
        idx = g["env_index"].to_numpy(np.int64)
        if not np.allclose(np.asarray(extras["value"])[idx], g["value"].to_numpy(np.float64)):
            raise ValueError(f"{state_file}: falls table and saved State disagree on the property values")
        first = replay.first_done(np.asarray(rollout(state, steps))[:, idx])
        df = g[["run_id", "property", "value", "region", "episode", "fall_time_s", "delta_s", "state_file"]].copy()
        df["teacher_fell"] = first >= 0
        df["teacher_survived_s"] = np.where(first >= 0, (first + 1) * dt, steps * dt)
        df["horizon_s"] = steps * dt
        df["teacher_time_gained_s"] = df["teacher_survived_s"] - n * dt
        rows.append(df)
        print(f"{state_file}: {len(idx)} falls, teacher survives {(~df.teacher_fell).mean():.2f} "
              f"({time.monotonic() - t0:.0f} s)", flush=True)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    out["teacher_run"] = teacher_record["run_cfg"].get("run_name")
    out["device_kind"], out["git_commit"] = provenance.device_kind(), provenance.git_commit()
    return out
