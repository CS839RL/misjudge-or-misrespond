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
    m = (args["target"] - reading) / args["w_norm"]
    return h + (args["on"] * m)[..., None] * args["u"]


def shift_intervention(layer: str, probe: Probe, target, u, on) -> iv.Intervention:
    """Per-env target (N,), unit direction u (N, d) and on/off flag (N,)."""
    w = jp.asarray(probe.w, dtype=jp.float32)
    args = {
        "w": w,
        "b": jp.float32(probe.b),
        "w_norm": jp.linalg.norm(w),
        "target": jp.asarray(target, dtype=jp.float32),
        "u": jp.asarray(u, dtype=jp.float32),
        "on": jp.asarray(on, dtype=jp.float32),
    }
    return iv.Intervention(layer=layer, fn=_shift, args=args)


def random_units(d: int, k: int, seed: int) -> np.ndarray:
    u = np.random.default_rng(seed).normal(size=(k, d))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def _make_rollout(venv, policy, probes_by_layer: dict[str, Probe], num_steps: int):
    base = venv.env.unwrapped
    feet = jp.asarray(base._feet_site_id)  # pylint: disable=protected-access
    readers = {k: (jp.asarray(p.w, jp.float32), jp.float32(p.b)) for k, p in probes_by_layer.items()}

    @jax.jit
    def rollout(state, intervention):
        def body(carry, _):
            s, fallen = carry
            action, extras = policy(s.obs, jax.random.PRNGKey(0), intervention)
            readings = jp.stack([extras["activations"][k] @ w + b for k, (w, b) in readers.items()], axis=-1)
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
    df = pd.DataFrame(out)
    df.loc[n_alive == 0, list(GAIT_FEATURES)] = np.nan
    return df


@dataclasses.dataclass(frozen=True)
class PatchGrid:
    layers: tuple[str, ...] = ("input", "h0", "h1", "h2")
    recipients: tuple[float, ...] = (3.0, 8.0)
    targets: tuple[float, ...] = (0.0, 3.0, 6.0, 9.0, 12.0, 15.0)
    n_random: int = 5
    envs: int = 32
    seconds: float = 8.0
    settle_s: float = 1.0
    commands: str = "fixed"
    vx: float = 1.0
    seed: int = 0


def run_patching(networks, params, run_cfg: dict, env, probes_by_layer: dict[str, Probe], grid: PatchGrid) -> pd.DataFrame:
    """All conditions; one row per env episode with its condition and features."""
    prop = record.property_eval(run_cfg, env)
    policy = mlp_history.make_inference_fn(networks)(params, deterministic=True)
    missing = set(grid.layers) - set(probes_by_layer)
    if missing:
        raise ValueError(f"no probe for layers {sorted(missing)}")
    reading_layers = tuple(l for l in networks.policy_network.layers if l in probes_by_layer)
    num_steps = int(round(grid.seconds / env.dt))
    rollout = _make_rollout(prop.venv, policy, {l: probes_by_layer[l] for l in reading_layers}, num_steps)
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
        w_unit = probe.w / np.linalg.norm(probe.w)
        dirs = np.vstack([w_unit[None], random_units(d, grid.n_random, seed=grid.seed + 17)])  # 0 = probe
        conds = [(th, t, k) for th in grid.recipients for t in grid.targets for k in range(len(dirs))]
        payloads = np.repeat([c[0] for c in conds], grid.envs).astype(np.float64)
        targets = np.repeat([c[1] for c in conds], grid.envs)
        ks = np.repeat([c[2] for c in conds], grid.envs)
        u = dirs[ks]
        df = run(payloads, shift_intervention(layer, probe, targets, u, np.ones(len(payloads))))
        df["layer"], df["kind"], df["k"] = layer, np.where(ks == 0, "probe", "random"), ks - 1
        df["recipient"], df["target"] = payloads, targets
        df["env"] = np.tile(env_idx, len(conds))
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


def summarize(eff: pd.DataFrame) -> pd.DataFrame:
    """Probe vs random (mean and max over directions), per layer and target, pooled over recipients.
    Rows with target == recipient (no gap) are dropped."""
    e = eff[eff.target != eff.recipient]
    probe = e[e.kind == "probe"].groupby(["layer", "target"])[["gait_effect", "action_effect", "fall_rate"]].mean()
    rnd = e[e.kind == "random"].groupby(["layer", "target", "k"])[["gait_effect", "action_effect"]].mean()
    rnd_mean = rnd.groupby(["layer", "target"]).mean().add_prefix("random_mean_")
    rnd_max = rnd.abs().groupby(["layer", "target"]).max().add_prefix("random_absmax_")
    return probe.join(rnd_mean).join(rnd_max).reset_index()
