"""Closed-loop command supervisor (docs/06 Q41): slow the robot down when its own estimate says the
conditions are hard, and compare with always-fast and always-slow commands.

The supervisor reads only what the robot has: an RMA student's estimate z (layer `estimate_layer`) after
every control step. It smooths z with an exponential moving average (time constant `tau_s`), declares the
condition hard when the smoothed estimate crosses `threshold` (below it for friction and motor strength,
above it for payload), and releases with hysteresis (`release_margin`). The forward command is `fast_vx`
normally and `slow_vx` while hard. The command is changed between steps, so the policy sees it one step
later, as a real supervisor's would be.

Episodes use the evaluation's keys and batching (`evaluate.evaluate`), so the "fast" and "slow" modes are
the fixed-command evaluations of Q40 B again, and every mode compares episode by episode with them. Records
falls and, as the cost of slowing down, the distance walked and the share of time spent slowed.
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
from drdiag.analysis import evaluate, replay
from drdiag.analysis import record as record_mod
from drdiag.envs import go1
from drdiag.policies import mlp_history


@dataclasses.dataclass(frozen=True)
class Supervisor:
    threshold: float
    hard_below: bool  # True: hard when the estimate is below the threshold (friction, motor strength)
    release_margin: float
    tau_s: float = 0.5
    fast_vx: float = 1.0
    slow_vx: float = 0.5


# Thresholds from the RMA students' estimates on held-out walking (probe_preds, 3 seeds, Q41): where the
# estimate's median enters the values with falls. Motor is set cautiously (its estimate reads high at falls, Q39).
DEFAULTS = {
    "friction_regions": dict(threshold=0.20, hard_below=True, release_margin=0.03),
    "motor_regions": dict(threshold=0.52, hard_below=True, release_margin=0.02),
    "payload_regions": dict(threshold=15.5, hard_below=False, release_margin=0.5),
}


def default_supervisor(run_cfg: dict, **overrides) -> Supervisor:
    return Supervisor(**{**DEFAULTS[run_cfg["domain_randomization"]["type"]], **overrides})


def evaluate_modes(
    env,
    networks,
    params,
    record: dict,
    out_dir: str | Path,
    values: Sequence[float],
    episodes_per_value: int,
    seconds: float,
    supervisor: Supervisor,
    modes: Sequence[str] = ("fast", "slow", "supervised"),
    batch_size: int = 2048,
    seed: int = 0,
) -> pd.DataFrame:
    """Runs each mode over the same episodes; writes <out_dir>/episodes.parquet and summary.json."""
    est = getattr(networks.policy_network, "estimate_layer", None)
    if "supervised" in modes and est is None:
        raise ValueError("the supervised mode needs a policy with an explicit estimate layer (an RMA student)")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    penv = record_mod.property_eval(record["run_cfg"], env)
    policy = mlp_history.make_inference_fn(networks)(params, deterministic=True)
    stepper = replay.Stepper(penv.venv, env.unwrapped, policy)  # the program every evaluation uses
    reset_at = jax.jit(penv.venv.reset_at)
    dt = env.dt
    num_steps = int(round(seconds / dt))
    alpha = float(min(1.0, dt / supervisor.tau_s))
    rid, device, commit = evaluate.run_id(record), provenance.device_kind(), provenance.git_commit()
    cpu = provenance.cpu_model()
    all_values = np.repeat(np.asarray(values, np.float64), episodes_per_value)
    regions = {float(v): penv.region(float(v)) for v in values}
    root = jax.random.PRNGKey(seed)
    sign = 1.0 if supervisor.hard_below else -1.0  # hard when sign * (threshold - ema) > 0
    rows, t0 = [], time.monotonic()

    for b, start in enumerate(range(0, len(all_values), batch_size)):
        ep = np.arange(start, min(start + batch_size, len(all_values)))
        vals = all_values[ep]
        keys = jax.vmap(lambda i: jax.random.fold_in(root, i))(jp.asarray(ep))
        state0 = reset_at(keys, jp.asarray(vals, jp.float32))
        n = len(ep)
        for mode in modes:
            vx0 = supervisor.slow_vx if mode == "slow" else supervisor.fast_vx
            s = go1.set_fixed_command(state0, vx0)
            fast_cmd = jp.tile(jp.array([supervisor.fast_vx, 0.0, 0.0]), (n, 1))
            slow_cmd = jp.tile(jp.array([supervisor.slow_vx, 0.0, 0.0]), (n, 1))
            ema, hard = None, jp.zeros((n,), bool)
            done_t, vx_t, hard_t = [], [], []
            for _ in range(num_steps):
                s, out = stepper.step(s)
                if mode == "supervised":
                    z = out["acts"][est][:, 0]
                    ema = z if ema is None else ema + alpha * (z - ema)
                    gap = sign * (supervisor.threshold - ema)  # > 0: on the hard side of the threshold
                    hard = jp.where(hard, gap > -supervisor.release_margin, gap > 0)
                    s = s.replace(info={**s.info, "command": jp.where(hard[:, None], slow_cmd, fast_cmd)})
                done_t.append(np.asarray(out["done"]))
                vx_t.append(np.asarray(out["linvel"][:, 0]))
                hard_t.append(np.asarray(hard) if mode == "supervised" else np.full(n, mode == "slow"))
            done, vx, slow = np.stack(done_t), np.stack(vx_t), np.stack(hard_t)
            first = replay.first_done(done)
            alive = np.arange(num_steps)[:, None] < np.where(first >= 0, first, num_steps)[None, :]
            steps_alive = alive.sum(0)
            dist = (vx * alive).sum(0) * dt
            first_slow = np.where(slow.any(0), slow.argmax(0), -1)
            for i, e in enumerate(ep):
                f = int(first[i])
                rows.append({
                    "run_id": rid, "property": penv.name, "value": float(vals[i]), "region": regions[float(vals[i])],
                    "episode": int(e), "mode": mode, "fell": f >= 0,
                    "fall_time_s": (f + 1) * dt if f >= 0 else np.nan,
                    "survived_s": steps_alive[i] * dt,
                    "distance_m": float(dist[i]),
                    "slow_frac": float((slow[:, i] & alive[:, i]).sum() / max(steps_alive[i], 1)),
                    "first_slow_s": (first_slow[i] + 1) * dt if first_slow[i] >= 0 else np.nan,
                    "eval_seed": seed, "device_kind": device, "cpu_model": cpu, "git_commit": commit,
                })
            print(f"batch {b} {mode:10s}: {(first >= 0).sum()} falls / {n} ({time.monotonic() - t0:.0f} s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "episodes.parquet", index=False)
    summ = df.groupby(["mode", "region"]).agg(episodes=("fell", "size"), fall_rate=("fell", "mean"),
                                              distance_m=("distance_m", "mean"), slow_frac=("slow_frac", "mean"))
    summary = {
        "run_id": rid, "device_kind": device, "cpu_model": cpu, "git_commit": commit,
        "versions": provenance.versions(),
        "supervisor": dataclasses.asdict(supervisor), "modes": list(modes),
        "settings": {"values": [float(v) for v in values], "episodes_per_value": episodes_per_value, "seconds": seconds,
                     "batch_size": batch_size, "seed": seed, "stepper": replay.STEPPER_VERSION},
        "by_mode_region": {f"{m}/{r}": {k: float(v) for k, v in row.items()} for (m, r), row in summ.iterrows()},
        "wall_s": round(time.monotonic() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return df
