"""Payload calibration: where does payload start to matter, and does the fall rule still hold?

The payload analogue of scripts/m1_env_checks.py. Rolls the robot out at fixed payload values (no
auto-reset) and reports, per payload:
  - fall rate and median time to fall, under the fall rule
  - trunk height / tilt percentiles of envs that never fell (after a 2 s settle). Payload makes
    the legs sag, so the height rule (default 0.15 m) can fire on a robot that is still standing;
    `candidate_rule_false_positive_rate` is the share of never-fallen envs the candidate rule would
    have called a fall at some step.
  - forward-speed tracking (policy mode): mean |vx - command| while alive and past the settle
  - motor load: mean |actuator force| and the share of steps where any actuator is at its limit

Two modes:

    # a trained policy (deterministic action, fixed forward command)
    python scripts/payload_env_checks.py --run_dir runs/m0_stock_go1
    # no policy: zero action, i.e. the PD controllers hold the default standing pose
    python scripts/payload_env_checks.py --stand --out results/payload_stand_checks.json

Falls are judged with the height/tilt rule (0.15 m / 60 deg) by default, even for a run trained with
another rule (e.g. the stock M0 policy, whose upside-down-only rule misses collapses in the feet-only
scene, where the trunk sinks through the floor). `--fall run` keeps the run's own rule.

Writes <run_dir>/payload_env_checks.json (policy mode) or --out.
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from mujoco_playground import registry

from drdiag.envs import go1, property_dr
from drdiag.envs.samplers import RegionSampler
from drdiag.train import stock

ENV_NAME = "Go1JoystickFlatTerrain"
DEFAULT_PAYLOADS = "0,1,2,3,4,5,6,7,8,9,10"
DEFAULT_FALL = {"rule": "height_tilt", "min_trunk_height": 0.15, "max_tilt_deg": 60}


def make_rollout(venv, policy, n_steps: int):
    """policy: obs -> action, or None for zero action."""
    base = venv.env.unwrapped
    act_key = jax.random.PRNGKey(0)  # unused by the deterministic policy, but required
    limit = jp.asarray(base.mj_model.actuator_forcerange[:, 1])

    @jax.jit
    def rollout(state):
        def body(s, _):
            if policy is None:
                action = jp.zeros((s.done.shape[0], base.action_size))
            else:
                action, _ = policy(s.obs, act_key)
            s = venv.step(s, action)
            force = jp.abs(s.data.actuator_force)
            rec = {
                "done": s.done,
                "height": jax.vmap(base.trunk_height)(s.data),
                "tilt_deg": jax.vmap(base.tilt_deg)(s.data),
                "vx": jax.vmap(base.get_local_linvel)(s.data)[:, 0],
                "act_force": force.mean(axis=-1),
                "saturated": (force >= 0.999 * limit).any(axis=-1),
            }
            return s, rec

        return jax.lax.scan(body, state, None, length=n_steps)[1]

    return rollout


def summarize(rec: dict, dt: float, settle_steps: int, vx_cmd: float | None, candidate: dict) -> dict:
    done = rec["done"].astype(bool)  # (T, N)
    n_steps, _ = done.shape
    fell = done.any(axis=0)
    first_fall = np.where(fell, done.argmax(axis=0), n_steps)
    alive = np.arange(n_steps)[:, None] < first_fall[None, :]
    past_settle = (np.arange(n_steps) >= settle_steps)[:, None]
    live = alive & past_settle

    out = {
        "fall_rate": float(fell.mean()),
        "median_time_to_fall_s": float(np.median(first_fall[fell]) * dt) if fell.any() else None,
        "mean_abs_actuator_force": float(rec["act_force"][live].mean()) if live.any() else None,
        "saturated_step_share": float(rec["saturated"][live].mean()) if live.any() else None,
        "walking_envs": int((~fell).sum()),
    }
    if vx_cmd is not None and live.any():
        out["mean_abs_vx_error"] = float(np.abs(rec["vx"][live] - vx_cmd).mean())
        out["mean_vx"] = float(rec["vx"][live].mean())

    walking = past_settle & ~fell[None, :]
    h, tilt = rec["height"][walking], rec["tilt_deg"][walking]
    if h.size:
        out.update(
            {
                "height_min": float(h.min()),
                "height_p0.1": float(np.percentile(h, 0.1)),
                "height_p1": float(np.percentile(h, 1)),
                "height_median": float(np.median(h)),
                "tilt_deg_max": float(tilt.max()),
                "tilt_deg_p99.9": float(np.percentile(tilt, 99.9)),
                "tilt_deg_median": float(np.median(tilt)),
            }
        )
        would_fall = (
            (rec["height"] < candidate["min_trunk_height"]) | (rec["tilt_deg"] > candidate["max_tilt_deg"])
        ) & walking
        out["candidate_rule_false_positive_rate"] = float(would_fall.any(axis=0)[~fell].mean())
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run_dir", help="trained run to roll out")
    mode.add_argument("--stand", action="store_true", help="zero action (PD holds the standing pose)")
    parser.add_argument("--fall", choices=["height_tilt", "run"], default="height_tilt",
                        help="fall rule: height/tilt 0.15 m / 60 deg (default), or the run's own rule")
    parser.add_argument("--out", help="output JSON (default: <run_dir>/payload_env_checks.json)")
    parser.add_argument("--payloads", default=DEFAULT_PAYLOADS, help="comma-separated payloads in kg")
    parser.add_argument("--envs_per_value", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--vx", type=float, default=1.0)
    parser.add_argument("--candidate_min_height", type=float, default=0.15)
    parser.add_argument("--candidate_max_tilt_deg", type=float, default=60.0)
    args = parser.parse_args()

    if args.stand:
        cfg = registry.get_default_config(ENV_NAME)
        cfg.impl = "jax"
        env, policy, record = go1.make_env(ENV_NAME, cfg, {"fall": DEFAULT_FALL}), None, None
        out = Path(args.out or "results/payload_stand_checks.json")
    else:
        env, policy, record = stock.load_run(args.run_dir)
        if args.fall == "height_tilt":  # same policy, env rebuilt with the height/tilt fall rule
            env_cfg, _ = stock.resolve_configs(record["run_cfg"])
            env = go1.make_env(record["run_cfg"]["env_name"], env_cfg, {**record["run_cfg"], "fall": DEFAULT_FALL})
        out = Path(args.out or Path(args.run_dir) / "payload_env_checks.json")

    # Sampler is irrelevant here: every env is reset at an explicit payload.
    venv = property_dr.PropertyVmapWrapper(env, RegionSampler(low=-1.0, high=100.0), property_dr.Payload(env.mj_model))
    payloads = [float(p) for p in args.payloads.split(",")]
    n_steps = int(round(args.seconds / env.dt))
    settle = int(round(2.0 / env.dt))
    candidate = {"min_trunk_height": args.candidate_min_height, "max_tilt_deg": args.candidate_max_tilt_deg}
    rollout = make_rollout(venv, policy, n_steps)

    per_value = {}
    for i, kg in enumerate(payloads):
        keys = jax.random.split(jax.random.PRNGKey(1000 + i), args.envs_per_value)
        state = venv.reset_at(keys, jp.full((args.envs_per_value,), kg))
        if policy is not None:
            state = go1.set_fixed_command(state, args.vx)
        rec = jax.tree_util.tree_map(np.asarray, rollout(state))
        r = summarize(rec, env.dt, settle, None if policy is None else args.vx, candidate)
        per_value[f"{kg:g}"] = r
        print(
            f"payload {kg:5.2f} kg  falls {r['fall_rate']:.2f}  height median {r.get('height_median', float('nan')):.3f}"
            f"  p0.1 {r.get('height_p0.1', float('nan')):.3f}  |vx err| {r.get('mean_abs_vx_error', float('nan')):.3f}"
            f"  saturated {r['saturated_step_share'] if r['saturated_step_share'] is not None else float('nan'):.3f}"
        )

    report = {
        "mode": "stand" if policy is None else "policy",
        "run_dir": None if args.stand else str(args.run_dir),
        "run_name": None if record is None else record["run_cfg"].get("run_name"),
        "fall_rule": DEFAULT_FALL if (record is None or args.fall == "height_tilt") else record["run_cfg"].get("fall", {"rule": "stock"}),
        "device": str(jax.devices()[0]),
        "command_vx": None if policy is None else args.vx,
        "seconds": args.seconds,
        "envs_per_value": args.envs_per_value,
        "candidate_rule": candidate,
        "per_payload_kg": per_value,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
