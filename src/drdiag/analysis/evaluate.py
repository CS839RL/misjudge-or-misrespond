"""Evaluation sweep and fall collection (docs/05 M3; inputs to the diagnosis in docs/03 §6).

For a trained run, roll out `episodes_per_value` episodes at each value of the run's hidden
property (deterministic mean action, no auto-reset, one episode per env), then:

1. **episodes table** — one row per episode: value, region, fell, time to fall, velocity tracking.
2. **fall states** — for every fall and every Δ in `deltas_s`, the simulator State Δ seconds before
   the fall, found by a second, identical rollout that copies each env's State at its own save step.
   States are saved per (batch, Δ) as whole batches (`state_io`), because a replay is only promised
   to be bitwise identical with the same batch shape it was recorded with.
3. **falls table** — one row per (fall, Δ): where its State is, and whether an unpatched replay from
   that State falls again at exactly the same step (`replay_reproduced`; False = INVALID, CLAUDE.md §5).

Indexing: the rollout's trajectory index t is the State after t + 1 control steps. A fall at index j
happened after j + 1 steps (time (j + 1)·dt). The State saved for Δ (n = round(Δ / dt) steps) is
index j − n; index −1 is the initial State. Replaying it, the fall comes at replay index n − 1.

Per-episode keys come from `fold_in(PRNGKey(seed), episode)`, so an episode is the same whatever
batch it lands in. Commands are the env's own random commands (re-drawn from the env's PRNG keys,
which live in the State) or a fixed forward command.
"""

import dataclasses
import json
import time
from pathlib import Path
from typing import Sequence

import jax
import jax.numpy as jp
import numpy as np
import pandas as pd

from drdiag import provenance
from drdiag.analysis import replay
from drdiag.envs import friction, go1, property_dr, state_io
from drdiag.envs.samplers import REGIONS, RegionSampler
from drdiag.policies import mlp_history


@dataclasses.dataclass(frozen=True)
class PropertyEnv:
    """A batched, non-resetting env that can be reset at chosen values of the run's property."""

    name: str
    key: str  # state.info key holding the episode's value
    sampler: RegionSampler  # the run's training distribution (for region labels)
    venv: object  # reset_at(keys, values), step(state, action)

    def region(self, value: float) -> str:
        return REGIONS[self.sampler.region_of(float(value))]


def property_env(run_cfg: dict, env) -> PropertyEnv:
    """PropertyEnv for a run config's "domain_randomization" section.

    Friction has its own wrapper; payload and motor strength go through `drdiag.envs.property_dr`
    (same dispatch as `record.property_eval`).
    """
    dr = run_cfg.get("domain_randomization")
    if not isinstance(dr, dict):
        raise ValueError(f"run randomizes no single property (domain_randomization = {dr!r})")
    sampler = RegionSampler.from_config(dr)
    if dr.get("type") == "friction_regions":
        return PropertyEnv("friction", friction.MU_KEY, sampler, friction.FrictionVmapWrapper(env, sampler))
    spec = property_dr.spec_for(dr, env.mj_model)
    return PropertyEnv(spec.name, spec.key, sampler, property_dr.PropertyVmapWrapper(env, sampler, spec))


def run_id(record: dict) -> str:
    cfg = record["run_cfg"]
    return f"{cfg['run_name']}_s{cfg['seed']}"


@jax.jit
def _keep_where(mask, new, old):
    """Per-env select over a batched pytree (mask: (N,)). Separate program: touches no physics."""
    return jax.tree_util.tree_map(lambda a, b: jp.where(mask.reshape(mask.shape + (1,) * (a.ndim - 1)), a, b), new, old)


def evaluate(
    env,
    networks,
    params,
    record: dict,
    out_dir: str | Path,
    values: Sequence[float],
    episodes_per_value: int,
    seconds: float,
    deltas_s: Sequence[float],
    commands: str = "random",
    vx: float = 1.0,
    batch_size: int = 2048,
    seed: int = 0,
    settle_s: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs the sweep, writes episodes.parquet, falls.parquet, states/*.pkl and summary.json."""
    if commands not in ("random", "fixed"):
        raise ValueError("commands must be 'random' or 'fixed'")
    out_dir = Path(out_dir)
    (out_dir / "states").mkdir(parents=True, exist_ok=True)
    # out_dir holds one evaluation: clear an earlier one so no stale State file survives.
    stale = [*(out_dir / "states").glob("b*_d*ms.pkl"),
             *(out_dir / f for f in ("episodes.parquet", "falls.parquet", "summary.json") if (out_dir / f).exists())]
    if stale:
        print(f"replacing the earlier evaluation in {out_dir} ({len(stale)} files)")
        for f in stale:
            f.unlink()
    penv = property_env(record["run_cfg"], env)
    policy = mlp_history.make_inference_fn(networks)(params, deterministic=True)
    dt = env.dt
    num_steps = int(round(seconds / dt))
    n_back = [int(round(d / dt)) for d in deltas_s]
    stepper = replay.Stepper(penv.venv, env.unwrapped, policy)  # every pass uses this one program
    reset_at = jax.jit(penv.venv.reset_at)
    rid, device, commit = run_id(record), provenance.device_kind(), provenance.git_commit()

    # Labels and tables use the configured values exactly; the simulator gets float32. (In float32,
    # 0.8 is 0.80000001, which the region test would call beyond a [., 0.8] training range.)
    all_values = np.repeat(np.asarray(values, np.float64), episodes_per_value)
    regions = {float(v): penv.region(float(v)) for v in values}
    root = jax.random.PRNGKey(seed)
    episodes, falls = [], []
    t_start = time.monotonic()
    for b, start in enumerate(range(0, len(all_values), batch_size)):
        ep = np.arange(start, min(start + batch_size, len(all_values)))
        vals = all_values[ep]  # float64, as configured
        keys = jax.vmap(lambda i: jax.random.fold_in(root, i))(jp.asarray(ep))
        state0 = reset_at(keys, jp.asarray(vals, jp.float32))
        if commands == "fixed":
            state0 = go1.set_fixed_command(state0, vx)

        _, out = stepper.run(state0, num_steps)
        fell = out["done"]
        err = np.linalg.norm(out["linvel"][..., :2] - out["command"][..., :2], axis=-1)
        first = replay.first_done(fell)  # trajectory index of the fall, −1 = no fall
        alive = np.arange(num_steps)[:, None] < np.where(first >= 0, first, num_steps)[None, :]
        settled = alive & (np.arange(num_steps)[:, None] >= int(round(settle_s / dt)))
        track = np.where(settled.any(0), (err * settled).sum(0) / np.maximum(settled.sum(0), 1), np.nan)

        for i, e in enumerate(ep):
            f = int(first[i])
            episodes.append({
                "run_id": rid, "property": penv.name, "value": float(vals[i]), "region": regions[float(vals[i])],
                "episode": int(e), "batch": b, "env_index": i, "fell": f >= 0,
                "fall_time_s": (f + 1) * dt if f >= 0 else np.nan,
                "survived_s": (f + 1) * dt if f >= 0 else num_steps * dt,
                "tracking_err_mps": float(track[i]), "commands": commands, "eval_seed": seed,
                "device_kind": device, "git_commit": commit,
            })
        if not (first >= 0).any():
            continue

        # Save step per (Δ, env): fall index − n; −1 = initial State; < −1 = fell too early for this Δ.
        targets = np.stack([np.where(first >= 0, first - n, -2) for n in n_back]).astype(np.int32)
        # Second pass, identical steps; copy each env's State when it reaches its save index.
        snaps, s = [state0] * len(n_back), state0
        for t in range(int(targets.max()) + 1):
            s, _ = stepper.step(s)
            for k in range(len(n_back)):
                if (targets[k] == t).any():
                    snaps[k] = _keep_where(jp.asarray(targets[k] == t), s, snaps[k])
        for k, (delta, n) in enumerate(zip(deltas_s, n_back)):
            has = targets[k] >= -1
            path = out_dir / "states" / f"b{b:03d}_d{int(round(delta * 1000)):04d}ms.pkl"
            state_io.save_state(
                path, snaps[k],
                extras={"save_index": targets[k], "episode": ep, "value": vals},
                meta={"run_id": rid, "batch": b, "delta_s": delta, "replay_steps": n, "dt": dt,
                      "replay_with": "drdiag.analysis.replay.Stepper, deterministic action, same batch shape"},
            )
            rfell = stepper.run(snaps[k], n)[1]["done"]
            rfirst = replay.first_done(rfell)
            for i in np.flatnonzero(first >= 0):
                falls.append({
                    "run_id": rid, "property": penv.name, "value": float(vals[i]), "region": regions[float(vals[i])],
                    "episode": int(ep[i]), "batch": b, "env_index": int(i),
                    "fall_time_s": (int(first[i]) + 1) * dt, "delta_s": float(delta),
                    "has_state": bool(has[i]), "save_index": int(targets[k, i]) if has[i] else None,
                    "state_file": str(path.relative_to(out_dir)) if has[i] else None,
                    "replay_reproduced": bool(rfirst[i] == n - 1) if has[i] else None,
                    "device_kind": device, "git_commit": commit,
                })
        print(f"batch {b}: {len(ep)} episodes, {(first >= 0).sum()} falls ({time.monotonic() - t_start:.0f} s)")

    episodes_df, falls_df = pd.DataFrame(episodes), pd.DataFrame(falls)
    episodes_df.to_parquet(out_dir / "episodes.parquet", index=False)
    falls_df.to_parquet(out_dir / "falls.parquet", index=False)
    summary = summarize(episodes_df, falls_df)
    summary.update({
        "run_id": rid, "device_kind": device, "git_commit": commit, "versions": provenance.versions(),
        "settings": {"values": [float(v) for v in values], "episodes_per_value": episodes_per_value,
                     "seconds": seconds, "deltas_s": list(deltas_s), "commands": commands, "vx": vx,
                     "seed": seed, "batch_size": batch_size},
        "wall_s": round(time.monotonic() - t_start, 1),
    })
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return episodes_df, falls_df


def summarize(episodes: pd.DataFrame, falls: pd.DataFrame) -> dict:
    by_value = episodes.groupby("value").agg(
        region=("region", "first"), episodes=("fell", "size"), falls=("fell", "sum"),
        tracking_err_mps=("tracking_err_mps", "mean"),
    )
    by_value["fall_rate"] = by_value["falls"] / by_value["episodes"]
    by_region = episodes.groupby("region")["fell"].agg(["size", "sum", "mean"])
    with_state = falls[falls["has_state"]] if len(falls) else falls
    return {
        "fall_rate_by_value": {
            f"{v:g}": {k: (float(x) if isinstance(x, (float, np.floating)) else (int(x) if isinstance(x, (int, np.integer)) else x))
                       for k, x in row.items()}
            for v, row in by_value.to_dict("index").items()
        },
        "fall_rate_by_region": {r: {"episodes": int(row["size"]), "falls": int(row["sum"]), "fall_rate": float(row["mean"])}
                                for r, row in by_region.to_dict("index").items()},
        "fall_states": int(len(with_state)),
        "replays_reproduced": int(with_state["replay_reproduced"].sum()) if len(with_state) else 0,
        "invalid_replays": int((~with_state["replay_reproduced"].astype(bool)).sum()) if len(with_state) else 0,
    }
