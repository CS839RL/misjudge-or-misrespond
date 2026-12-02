"""Causal test of the probe direction: does setting the payload reading change how the robot walks?
(docs/03 §5, step 1 of the H2 test; property-agnostic.)

At one layer, every control step, the recipient's activation is moved along a unit direction u by

    h' = h + on · ((target − (w·h + b)) / ‖w‖) · u

With u = w/‖w‖ this is exactly `interventions.set_along`: the linear probe now reads `target`, and
everything orthogonal to w is unchanged. With u a random unit vector, the activation moves by the
same amount at every step but in a direction unrelated to the probe (matched-size control). With
on = 0 it is the unpatched policy.

The experiment holds the true property fixed at a recipient value θ and sets the reading to targets
T. Each patched run is paired (same reset key, same commands) with
  base(θ)  the unpatched policy at true θ — what the patch changes
  ref(T)   the unpatched policy at true T — where the behaviour should move if the policy acts on
           its reading
and the effect is the fraction of the base→ref change the patch produces, on a vector of gait
features (standardized) and, separately, on the mean action:

    effect = <g_patch − g_base, g_ref − g_base> / ‖g_ref − g_base‖²

1 = the patched robot walks like a robot that really carries T; 0 = no change toward it.

Two directions (`directions`):
  probe     u = w/‖w‖, moved so the probe reads T (above)
  meandiff  u = β/‖β‖ with β the per-unit slope of the activations on the property over the probing
            dataset (how the layer actually moves per kg when the property changes); moved by
            (T − r)·‖β‖, r the probe's current reading, i.e. as far as it would move if the
            property went from r to T. `random_md` are its matched-size random controls.

For payload the action effect is the primary measure: the patch changes the belief, not the mass,
so a policy that acts on the belief can move its gait *away* from a truly heavier robot's (it
over-compensates for a load it does not carry), while its actions move toward that robot's actions.
`pooled_effects` gives one number per layer and direction, pooled over targets and recipients
(Σ⟨Δpatch, Δref⟩ / Σ‖Δref‖², so targets close to the recipient cannot blow up), with a bootstrap
95% interval over robots.
"""

import dataclasses
from typing import Sequence

import jax
import jax.numpy as jp
import numpy as np
import pandas as pd

from drdiag.analysis import record
from drdiag.analysis.probes import Probe
from drdiag.envs import go1
from drdiag.policies import interventions as iv
from drdiag.policies import mlp_history

GAIT_FEATURES = ("height", "vx", "torque", "duty", "step_freq", "swing_height", "thigh", "calf")
THIGH = np.array([1, 4, 7, 10])  # joint indices within qpos[7:19] (FR, FL, RR, RL × hip/thigh/calf)
CALF = np.array([2, 5, 8, 11])


def _shift(h, args):
    reading = h @ args["w"] + args["b"]
    m = (args["target"] - reading) * args["scale"]
    return h + (args["on"] * m)[..., None] * args["u"]


def shift_intervention(layer: str, probe: Probe, target, u, on, scale=None) -> iv.Intervention:
    """h + on · (target − probe reading) · scale · u, per env: target (N,), unit u (N, d), on (N,),
    scale (N,) (default 1/‖w‖: with u = w/‖w‖ the probe then reads exactly `target`)."""
    w = jp.asarray(probe.w, dtype=jp.float32)
    n = np.shape(target)[0]
    if scale is None:
        scale = np.full(n, 1.0 / np.linalg.norm(probe.w))
    args = {
        "w": w,
        "b": jp.float32(probe.b),
        "scale": jp.asarray(scale, dtype=jp.float32),
        "target": jp.asarray(target, dtype=jp.float32),
        "u": jp.asarray(u, dtype=jp.float32),
        "on": jp.asarray(on, dtype=jp.float32),
    }
    return iv.Intervention(layer=layer, fn=_shift, args=args)


def mean_difference_direction(acts: np.ndarray, values: np.ndarray) -> np.ndarray:
    """β: per-unit least-squares slope of the activations on the property (units per property unit),
    i.e. the mean-difference direction using every value rather than two groups."""
    a = np.asarray(acts, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    yc = y - y.mean()
    return (a - a.mean(axis=0)).T @ yc / (yc @ yc)


def random_units(d: int, k: int, seed: int) -> np.ndarray:
    u = np.random.default_rng(seed).normal(size=(k, d))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def _make_rollout(venv, policy, probes_by_layer: dict[str, Probe], num_steps: int, ood_params: dict | None = None):
    """ood_params: layer -> (mean, precision) (diagnose.OODScorer.params); records the Mahalanobis
    distance of each such layer's activation (after any patch) from training-like activations."""
    base = venv.env.unwrapped
    feet = jp.asarray(base._feet_site_id)  # pylint: disable=protected-access
    readers = {k: (jp.asarray(p.w, jp.float32), jp.float32(p.b)) for k, p in probes_by_layer.items()}
    ood_params = dict(ood_params or {})

    @jax.jit
    def rollout(state, intervention):
        def body(carry, _):
            s, fallen = carry
            action, extras = policy(s.obs, jax.random.PRNGKey(0), intervention)
            readings = jp.stack([extras["activations"][k] @ w + b for k, (w, b) in readers.items()], axis=-1)
            mahal = {}
            for k, (m, prec) in ood_params.items():
                x = extras["activations"][k] - m
                mahal[k] = jp.sqrt(jp.maximum(jp.sum((x @ prec) * x, axis=-1), 0.0))
            prev_contact = s.info["last_contact"]
            s = venv.step(s, action)
            d = s.data
            rec = {
                "alive": ~fallen,
                "height": jax.vmap(base.trunk_height)(d),
                "vx": jax.vmap(base.get_local_linvel)(d)[:, 0],
                "torque": jp.abs(d.actuator_force).mean(axis=-1),
                "contact": s.info["last_contact"],
                "touchdown": s.info["last_contact"] & ~prev_contact,
                "foot_z": d.site_xpos[:, feet, 2],
                "qpos": d.qpos[:, 7:19],
                "action": action,
                "readings": readings,
                "mahal": mahal,
            }
            return (s, fallen | s.done.astype(bool)), rec

        fallen0 = jp.zeros(state.done.shape, dtype=bool)
        (_, fallen), recs = jax.lax.scan(body, (state, fallen0), None, length=num_steps)
        return recs, fallen

    return rollout


def episode_features(recs: dict, fallen: np.ndarray, dt: float, settle_s: float, reading_layers: Sequence[str]):
    """Per-env features over steps after `settle_s` while alive. Returns a DataFrame (one row per env)."""
    alive = recs["alive"] & (np.arange(recs["alive"].shape[0])[:, None] * dt >= settle_s)  # (T, N)
    n_alive = alive.sum(axis=0)
    safe = np.maximum(n_alive, 1)

    def mean_t(x):  # (T, N) -> (N,)
        return (x * alive).sum(axis=0) / safe

    contact = recs["contact"].astype(np.float64)  # (T, N, 4)
    swing = (1.0 - contact) * alive[..., None]
    out = {
        "height": mean_t(recs["height"]),
        "vx": mean_t(recs["vx"]),
        "torque": mean_t(recs["torque"]),
        "duty": mean_t(contact.mean(axis=-1)),
        "step_freq": (recs["touchdown"] * alive[..., None]).sum(axis=(0, 2)) / (4 * safe * dt),
        "swing_height": (recs["foot_z"] * swing).sum(axis=(0, 2)) / np.maximum(swing.sum(axis=(0, 2)), 1),
        "thigh": mean_t(recs["qpos"][..., THIGH].mean(axis=-1)),
        "calf": mean_t(recs["qpos"][..., CALF].mean(axis=-1)),
        "fell": fallen.astype(bool),
        "alive_s": n_alive * dt,
    }
    for i in range(recs["action"].shape[-1]):
        out[f"a{i}"] = mean_t(recs["action"][..., i])
    for i, layer in enumerate(reading_layers):
        out[f"read/{layer}"] = mean_t(recs["readings"][..., i])
    for layer, v in recs.get("mahal", {}).items():
        out[f"mahal/{layer}"] = mean_t(v)
    df = pd.DataFrame(out)
    df.loc[n_alive == 0, list(GAIT_FEATURES)] = np.nan
    return df


@dataclasses.dataclass(frozen=True)
class PatchGrid:
    layers: tuple[str, ...] = ("input", "h0", "h1", "h2")
    recipients: tuple[float, ...] = (3.0, 8.0)
    targets: tuple[float, ...] = (0.0, 3.0, 6.0, 9.0, 12.0, 15.0)
    n_random: int = 20
    max_envs: int = 6144  # envs per rollout batch (conditions are split into chunks of at most this)
    envs: int = 32
    seconds: float = 8.0
    settle_s: float = 1.0
    commands: str = "fixed"
    vx: float = 1.0
    seed: int = 0
    directions: tuple[str, ...] = ("probe", "meandiff")


def run_patching(
    networks, params, run_cfg: dict, env, probes_by_layer: dict[str, Probe], grid: PatchGrid,
    meandiff: dict[str, np.ndarray] | None = None,
    ood_params: dict | None = None,
) -> pd.DataFrame:
    """All conditions; one row per env episode with its condition and features.
    meandiff: layer -> β (needed when grid.directions includes "meandiff").
    ood_params: layer -> (mean, precision) for the Mahalanobis distance (diagnose.OODScorer.params)."""
    if "meandiff" in grid.directions and (meandiff is None or set(grid.layers) - set(meandiff)):
        raise ValueError("meandiff directions need β for every patched layer")
    prop = record.property_eval(run_cfg, env)
    policy = mlp_history.make_inference_fn(networks)(params, deterministic=True)
    missing = set(grid.layers) - set(probes_by_layer)
    if missing:
        raise ValueError(f"no probe for layers {sorted(missing)}")
    reading_layers = tuple(l for l in networks.policy_network.layers if l in probes_by_layer)
    num_steps = int(round(grid.seconds / env.dt))
    rollout = _make_rollout(prop.venv, policy, {l: probes_by_layer[l] for l in reading_layers}, num_steps, ood_params)
    reset_at = jax.jit(prop.venv.reset_at)
    env_keys = jax.random.split(jax.random.PRNGKey(grid.seed), grid.envs)  # shared by every condition

    def run(payloads: np.ndarray, intervention):
        n_cond = len(payloads) // grid.envs
        keys = jp.tile(env_keys, (n_cond, 1))
        state = reset_at(keys, jp.asarray(payloads, dtype=jp.float32))
        if grid.commands == "fixed":
            state = go1.set_fixed_command(state, grid.vx)
        recs, fallen = rollout(state, intervention)
        recs = jax.tree_util.tree_map(np.asarray, recs)
        return episode_features(recs, np.asarray(fallen), env.dt, grid.settle_s, reading_layers)

    frames = []
    env_idx = np.tile(np.arange(grid.envs), 1)

    # Unpatched references at every recipient and target value (a no-op intervention on the first
    # patched layer keeps one compiled rollout per layer).
    ref_vals = sorted(set(grid.recipients) | set(grid.targets))
    payloads = np.repeat(np.asarray(ref_vals, dtype=np.float64), grid.envs)
    n = len(payloads)
    layer0 = grid.layers[0]
    d0 = probes_by_layer[layer0].w.shape[0]
    off = shift_intervention(layer0, probes_by_layer[layer0], np.zeros(n), np.zeros((n, d0)), np.zeros(n))
    df = run(payloads, off)
    df["layer"], df["kind"], df["k"] = "none", "none", -1
    df["recipient"], df["target"] = payloads, np.nan
    df["env"] = np.tile(env_idx, len(ref_vals))
    frames.append(df)

    for layer in grid.layers:
        probe = probes_by_layer[layer]
        d = probe.w.shape[0]
        rand = random_units(d, grid.n_random, seed=grid.seed + 17)
        # (kind, k, unit direction, scale): each direction is followed by its matched random controls.
        dirs = []
        if "probe" in grid.directions:
            s = 1.0 / np.linalg.norm(probe.w)
            dirs.append(("probe", -1, probe.w / np.linalg.norm(probe.w), s))
            dirs += [("random", k, rand[k], s) for k in range(grid.n_random)]
        if "meandiff" in grid.directions:
            beta = np.asarray(meandiff[layer], dtype=np.float64)
            s = float(np.linalg.norm(beta))
            dirs.append(("meandiff", -1, beta / s, s))
            dirs += [("random_md", k, rand[k], s) for k in range(grid.n_random)]
        conds = [(th, t, j) for th in grid.recipients for t in grid.targets for j in range(len(dirs))]
        per_chunk = max(1, grid.max_envs // grid.envs)
        for c0 in range(0, len(conds), per_chunk):
            chunk = conds[c0 : c0 + per_chunk]
            payloads = np.repeat([c[0] for c in chunk], grid.envs).astype(np.float64)
            targets = np.repeat([c[1] for c in chunk], grid.envs)
            js = np.repeat([c[2] for c in chunk], grid.envs)
            u = np.stack([dirs[j][2] for j in js])
            scale = np.array([dirs[j][3] for j in js])
            df = run(payloads, shift_intervention(layer, probe, targets, u, np.ones(len(payloads)), scale))
            df["layer"] = layer
            df["kind"] = [dirs[j][0] for j in js]
            df["k"] = [dirs[j][1] for j in js]
            df["recipient"], df["target"] = payloads, targets
            df["env"] = np.tile(env_idx, len(chunk))
            frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out["property"] = prop.name
    out["run_name"] = run_cfg.get("run_name")
    out["device"] = str(jax.devices()[0])
    return out


def _projection(delta: np.ndarray, gap: np.ndarray) -> float:
    g2 = float(gap @ gap)
    return float(delta @ gap / g2) if g2 > 0 else float("nan")


def effects(episodes: pd.DataFrame) -> pd.DataFrame:
    """Per (layer, kind, k, recipient, target): gait and action effect toward ref(target), fall rate,
    and mean probe readings. Gait features are standardized by their spread across unpatched episodes."""
    action_cols = [c for c in episodes.columns if c.startswith("a") and c[1:].isdigit()]
    read_cols = [c for c in episodes.columns if c.startswith("read/")]
    ref = episodes[episodes.kind == "none"]
    scale = ref[list(GAIT_FEATURES)].std().replace(0, 1.0).to_numpy()
    ref_by = {v: g.set_index("env") for v, g in ref.groupby("recipient")}

    rows = []
    patched = episodes[episodes.kind != "none"]
    for (layer, kind, k, th, t), g in patched.groupby(["layer", "kind", "k", "recipient", "target"]):
        g = g.set_index("env")
        base, tref = ref_by[th].loc[g.index], ref_by[t].loc[g.index]
        ok = g[list(GAIT_FEATURES)].notna().all(axis=1) & base[list(GAIT_FEATURES)].notna().all(axis=1)
        ok &= tref[list(GAIT_FEATURES)].notna().all(axis=1)
        gp, gb, gr = (x.loc[ok, list(GAIT_FEATURES)].to_numpy() / scale for x in (g, base, tref))
        ap, ab, ar = (x.loc[ok, action_cols].to_numpy() for x in (g, base, tref))
        row = {
            "layer": layer, "kind": kind, "k": k, "recipient": th, "target": t, "envs": int(ok.sum()),
            "gait_effect": _projection((gp - gb).mean(0), (gr - gb).mean(0)) if ok.any() else np.nan,
            "action_effect": _projection((ap - ab).mean(0), (ar - ab).mean(0)) if ok.any() else np.nan,
            "action_change": float(np.linalg.norm((ap - ab).mean(0))) if ok.any() else np.nan,
            "ref_action_gap": float(np.linalg.norm((ar - ab).mean(0))) if ok.any() else np.nan,
            "fall_rate": float(g.fell.mean()),
            "base_fall_rate": float(base.fell.mean()),
        }
        for f, s in zip(GAIT_FEATURES, scale):
            row[f"d_{f}"] = float((g.loc[ok, f] - base.loc[ok, f]).mean())
            row[f"gap_{f}"] = float((tref.loc[ok, f] - base.loc[ok, f]).mean())
        for c in read_cols:
            row[c] = float(g[c].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _pooled(delta_p: list, delta_r: list) -> float:
    num = sum(float(p @ r) for p, r in zip(delta_p, delta_r))
    den = sum(float(r @ r) for r in delta_r)
    return num / den if den > 0 else float("nan")


def pooled_effects(episodes: pd.DataFrame, n_boot: int = 200, seed: int = 0,
                   boot_kinds: tuple[str, ...] = ("probe", "meandiff")) -> pd.DataFrame:
    """One row per (layer, kind, k, measure): effect pooled over every (recipient, target) pair with
    target != recipient, Σ⟨Δpatch, Δref⟩ / Σ‖Δref‖², and a 95% bootstrap interval that resamples
    robots (env index, shared by all conditions, so pairing is kept). measure: "action" or "gait".
    Intervals only for `boot_kinds` (the random controls are compared as a set, not one by one)."""
    action_cols = [c for c in episodes.columns if c.startswith("a") and c[1:].isdigit()]
    gait_cols = list(GAIT_FEATURES)
    ref = episodes[episodes.kind == "none"]
    scale = ref[gait_cols].std().replace(0, 1.0).to_numpy()
    envs = np.sort(episodes.env.unique())
    pos = {e: i for i, e in enumerate(envs)}

    def table(df, cols, sc=1.0):  # (envs, F) with NaN where the robot never walked
        out = np.full((len(envs), len(cols)), np.nan)
        out[[pos[e] for e in df.env], :] = df[cols].to_numpy() / sc
        return out

    ref_tabs = {m: {v: table(g, cols, sc) for v, g in ref.groupby("recipient")}
                for m, cols, sc in (("action", action_cols, 1.0), ("gait", gait_cols, scale))}
    rng = np.random.default_rng(seed)
    boots = [np.arange(len(envs))] + [rng.integers(0, len(envs), len(envs)) for _ in range(n_boot)]

    rows = []
    patched = episodes[(episodes.kind != "none") & (episodes.target != episodes.recipient)]
    for (layer, kind, k), g in patched.groupby(["layer", "kind", "k"]):
        for measure, cols, sc in (("action", action_cols, 1.0), ("gait", gait_cols, scale)):
            pairs = []
            for (th, t), c in g.groupby(["recipient", "target"]):
                pairs.append((table(c, cols, sc), ref_tabs[measure][th], ref_tabs[measure][t]))
            vals = []
            for idx in (boots if kind in boot_kinds else boots[:1]):
                dp, dr = [], []
                for p, b, r in pairs:
                    ok = ~(np.isnan(p[idx]).any(1) | np.isnan(b[idx]).any(1) | np.isnan(r[idx]).any(1))
                    if ok.any():
                        dp.append((p[idx][ok] - b[idx][ok]).mean(0))
                        dr.append((r[idx][ok] - b[idx][ok]).mean(0))
                vals.append(_pooled(dp, dr))
            lo, hi = np.nanpercentile(vals[1:], [2.5, 97.5]) if len(vals) > 1 else (np.nan, np.nan)
            rows.append({"layer": layer, "kind": kind, "k": k, "measure": measure,
                         "effect": vals[0], "lo": float(lo), "hi": float(hi)})
    return pd.DataFrame(rows)


def summarize(pooled: pd.DataFrame, episodes: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per (layer, direction, measure): the direction's pooled effect with its interval, its matched
    random controls (probe ↔ random, meandiff ↔ random_md), and
      specific      effect − mean of the random controls (the part a same-size push does not give)
      p_random      (1 + #random with effect ≥ the direction's) / (1 + #random): one-sided rank test
      beats_all     the direction's effect exceeds every random control's |effect|
    With `episodes` (and mahal/<layer> columns), also the median Mahalanobis distance of the patched
    layer under the direction, under its random controls and unpatched."""
    rows = []
    for (layer, measure), g in pooled.groupby(["layer", "measure"]):
        for kind, ctrl in (("probe", "random"), ("meandiff", "random_md")):
            main = g[g.kind == kind]
            if main.empty:
                continue
            r = g[g.kind == ctrl].effect.to_numpy()
            eff = main.effect.item()
            row = {"layer": layer, "direction": kind, "measure": measure,
                   "effect": eff, "lo": main.lo.item(), "hi": main.hi.item(),
                   "random_mean": float(np.mean(r)) if len(r) else np.nan,
                   "random_absmax": float(np.max(np.abs(r))) if len(r) else np.nan,
                   "specific": eff - float(np.mean(r)) if len(r) else np.nan,
                   "p_random": float((1 + np.sum(r >= eff)) / (1 + len(r))) if len(r) else np.nan,
                   "beats_all": bool(len(r) and eff > np.max(np.abs(r))),
                   "n_random": int(len(r))}
            col = f"mahal/{layer}"
            if episodes is not None and col in episodes.columns:
                e = episodes[episodes.layer == layer]
                row["mahal_dir"] = float(e.loc[e.kind == kind, col].median())
                row["mahal_random"] = float(e.loc[e.kind == ctrl, col].median())
                row["mahal_unpatched"] = float(episodes.loc[episodes.kind == "none", col].median())
            rows.append(row)
    return pd.DataFrame(rows)
