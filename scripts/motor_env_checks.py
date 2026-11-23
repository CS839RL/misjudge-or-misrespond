"""Motor-strength calibration: where does weak motor strength start to matter, and does the fall rule hold?

The motor-strength analogue of scripts/payload_env_checks.py (same report, same summary function).
Rolls the robot out at fixed motor strengths k (no auto-reset; k = 1 is nominal) and reports per k:
  - fall rate and median time to fall, under the fall rule
  - trunk height / tilt percentiles of envs that never fell (after a 2 s settle); weak motors make
    the legs sag, so `candidate_rule_false_positive_rate` checks the 0.15 m / 60 deg rule never fires
    on a robot that is still walking
  - velocity tracking (policy mode): mean |v_xy - command_xy| while alive and past the settle
  - motor load: mean |actuator force|, and the share of steps where any motor is at **its own**
    torque limit (k x nominal; payload_env_checks uses the nominal limit, which is right there)

    # a trained policy (deterministic action), random commands as in training
    python scripts/motor_env_checks.py --run_dir runs/m0_stock_go1 --commands random
    # no policy: zero action, i.e. the (scaled) servos hold the default standing pose
    python scripts/motor_env_checks.py --stand --out results/motor_stand_checks.json

Writes <run_dir>/motor_env_checks.json (policy mode) or --out.
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from mujoco_playground import registry
from payload_env_checks import DEFAULT_FALL, ENV_NAME, summarize  # same directory

from drdiag.envs import go1, property_dr
from drdiag.envs.samplers import RegionSampler
from drdiag.train import stock

DEFAULT_KS = "0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.6,0.7,0.8,0.9,1.0,1.2"


def make_rollout(venv, policy, n_steps: int):
    """policy: obs -> action, or None for zero action."""
    base = venv.env.unwrapped
    act_key = jax.random.PRNGKey(0)  # unused by the deterministic policy, but required
    nominal_limit = jp.asarray(base.mj_model.actuator_forcerange[:, 1])
    key = venv.spec.key

    @jax.jit
    def rollout(state):
        def body(s, _):
            if policy is None:
                action = jp.zeros((s.done.shape[0], base.action_size))
            else:
                action, _ = policy(s.obs, act_key)
            s = venv.step(s, action)
            force = jp.abs(s.data.actuator_force)
            limit = s.info[key][:, None] * nominal_limit[None, :]  # each env's own torque limit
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


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run_dir", help="trained run to roll out")
    mode.add_argument("--stand", action="store_true", help="zero action (servos hold the standing pose)")
    parser.add_argument("--fall", choices=["height_tilt", "run"], default="height_tilt",
                        help="fall rule: height/tilt 0.15 m / 60 deg (default), or the run's own rule")
    parser.add_argument("--out", help="output JSON (default: <run_dir>/motor_env_checks.json)")
    parser.add_argument("--ks", default=DEFAULT_KS, help="comma-separated motor strengths (1 = nominal)")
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
        out = Path(args.out or "results/motor_stand_checks.json")
    else:
        env, policy, record = stock.load_run(args.run_dir)
        # Same policy; env rebuilt with the chosen fall rule and push setting.
        run_cfg = dict(record["run_cfg"])
        if args.fall == "height_tilt":
            run_cfg["fall"] = DEFAULT_FALL
        env_cfg, _ = stock.resolve_configs(run_cfg)
        env_cfg.pert_config.enable = bool(args.pushes)
        env = go1.make_env(run_cfg["env_name"], env_cfg, run_cfg)
        out = Path(args.out or Path(args.run_dir) / "motor_env_checks.json")

    # Sampler is irrelevant here: every env is reset at an explicit strength.
    venv = property_dr.PropertyVmapWrapper(env, RegionSampler(low=0.0, high=10.0), property_dr.MotorStrength(env.mj_model))
    ks = [float(k) for k in args.ks.split(",")]
    n_steps = int(round(args.seconds / env.dt))
    settle = int(round(2.0 / env.dt))
    candidate = {"min_trunk_height": args.candidate_min_height, "max_tilt_deg": args.candidate_max_tilt_deg}
    rollout = make_rollout(venv, policy, n_steps)

    per_value = {}
    for i, k in enumerate(ks):
        keys = jax.random.split(jax.random.PRNGKey(1000 + i), args.envs_per_value)
        state = venv.reset_at(keys, jp.full((args.envs_per_value,), k))
        if policy is not None and args.commands == "fixed":
            state = go1.set_fixed_command(state, args.vx)
        rec = jax.tree_util.tree_map(np.asarray, rollout(state))
        r = summarize(rec, env.dt, settle, policy is not None, candidate)
        per_value[f"{k:g}"] = r
        nan = float("nan")
        print(
            f"k {k:5.2f}  falls {r['fall_rate']:.2f}  height median {r.get('height_median', nan):.3f}"
            f"  p0.1 {r.get('height_p0.1', nan):.3f}  |v err| {r.get('mean_xy_tracking_error', nan):.3f}"
            f"  saturated {r['saturated_step_share'] if r['saturated_step_share'] is not None else nan:.3f}"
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
        "per_motor_k": per_value,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
