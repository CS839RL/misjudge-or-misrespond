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

Conditions (policy mode): `--commands fixed` (default) holds a forward command `--vx`;
`--commands random` lets the env sample and resample commands as in training (vx up to 1.5 m/s,
vy 0.8, yaw rate 1.2). `--pushes` turns on the env's random velocity kicks (off in the stock config).
Tracking error is |v_xy - command_xy| either way.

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
DEFAULT_PAYLOADS = "0,2,4,6,8,10,12,15,18,21,25,30"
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
                "v_xy": jax.vmap(base.get_local_linvel)(s.data)[:, :2],
                "cmd_xy": s.info["command"][:, :2],
                "act_force": force.mean(axis=-1),
                "saturated": (force >= 0.999 * limit).any(axis=-1),
            }
            return s, rec

        return jax.lax.scan(body, state, None, length=n_steps)[1]

    return rollout


def summarize(rec: dict, dt: float, settle_steps: int, track: bool, candidate: dict) -> dict:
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
    if track and live.any():
        err = np.linalg.norm(rec["v_xy"] - rec["cmd_xy"], axis=-1)
        out["mean_xy_tracking_error"] = float(err[live].mean())
        out["mean_vx"] = float(rec["v_xy"][..., 0][live].mean())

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
    parser.add_argument("--commands", choices=["fixed", "random"], default="fixed")
    parser.add_argument("--vx", type=float, default=1.0, help="forward command for --commands fixed")
    parser.add_argument("--pushes", action="store_true", help="enable the env's random velocity kicks")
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
        # Same policy; env rebuilt with the chosen fall rule and push setting.
        run_cfg = dict(record["run_cfg"])
        if args.fall == "height_tilt":
            run_cfg["fall"] = DEFAULT_FALL
        env_cfg, _ = stock.resolve_configs(run_cfg)
        env_cfg.pert_config.enable = bool(args.pushes)
        env = go1.make_env(run_cfg["env_name"], env_cfg, run_cfg)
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
        if policy is not None and args.commands == "fixed":
            state = go1.set_fixed_command(state, args.vx)
        rec = jax.tree_util.tree_map(np.asarray, rollout(state))
        r = summarize(rec, env.dt, settle, policy is not None, candidate)
        per_value[f"{kg:g}"] = r
        print(
            f"payload {kg:5.2f} kg  falls {r['fall_rate']:.2f}  height median {r.get('height_median', float('nan')):.3f}"
            f"  p0.1 {r.get('height_p0.1', float('nan')):.3f}  |v err| {r.get('mean_xy_tracking_error', float('nan')):.3f}"
            f"  saturated {r['saturated_step_share'] if r['saturated_step_share'] is not None else float('nan'):.3f}"
        )

    report = {
        "mode": "stand" if policy is None else "policy",
        "run_dir": None if args.stand else str(args.run_dir),
        "run_name": None if record is None else record["run_cfg"].get("run_name"),
        "fall_rule": DEFAULT_FALL if (record is None or args.fall == "height_tilt") else record["run_cfg"].get("fall", {"rule": "stock"}),
        "device": str(jax.devices()[0]),
        "commands": None if policy is None else args.commands,
        "command_vx": args.vx if (policy is not None and args.commands == "fixed") else None,
        "pushes": bool(args.pushes) and policy is not None,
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
