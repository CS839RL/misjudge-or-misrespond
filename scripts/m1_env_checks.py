"""M1 checks that need a walking policy: slip vs friction, and fall-rule calibration.

    python scripts/m1_env_checks.py --run_dir runs/m0_stock_go1

Rolls the run's policy out at fixed friction values (deterministic action, fixed forward command,
no auto-reset) and writes <run_dir>/m1_env_checks.json with, per mu:
  - stance slip: mean horizontal speed of feet that are in floor contact on two consecutive
    control steps (after a 2 s settle, before any fall). Should rise monotonically as mu drops.
  - fall rate under the run's own fall rule
  - trunk height / tilt percentiles over walking steps of envs that never fell; the height/tilt
    fall thresholds (docs/06 Q17) must sit well outside these, so the rule never fires on a robot
    that is still walking. `candidate_rule_false_positive_rate` is the share of those never-fallen
    envs that the candidate rule would have called a fall.
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from drdiag.envs import friction, go1
from drdiag.envs.samplers import RegionSampler
from drdiag.train import stock

DEFAULT_MUS = "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2"


def make_rollout(venv, policy, n_steps: int):
    feet = venv.env.unwrapped._feet_site_id  # pylint: disable=protected-access
    base = venv.env.unwrapped
    act_key = jax.random.PRNGKey(0)  # unused by the deterministic policy, but required

    @jax.jit
    def rollout(state):
        def body(s, _):
            action, _ = policy(s.obs, act_key)
            s = venv.step(s, action)
            rec = {
                "done": s.done,
                "feet_xy": s.data.site_xpos[:, feet, :2],
                "contact": s.info["last_contact"],
                "height": jax.vmap(base.trunk_height)(s.data),
                "tilt_deg": jax.vmap(base.tilt_deg)(s.data),
            }
            return s, rec

        return jax.lax.scan(body, state, None, length=n_steps)[1]

    return rollout


def summarize(rec: dict, dt: float, settle_steps: int, candidate: dict) -> dict:
    done = rec["done"].astype(bool)  # (T, N)
    n_steps, _ = done.shape
    fell = done.any(axis=0)
    first_fall = np.where(fell, done.argmax(axis=0), n_steps)
    alive = np.arange(n_steps)[:, None] < first_fall[None, :]  # (T, N)

    # Stance slip: feet in contact at t-1 and t, both steps alive and past the settle period.
    speed = np.linalg.norm(np.diff(rec["feet_xy"], axis=0), axis=-1) / dt  # (T-1, N, 4)
    stance = rec["contact"][1:].astype(bool) & rec["contact"][:-1].astype(bool)
    ok = (alive[1:] & (np.arange(1, n_steps) >= settle_steps)[:, None])[..., None] & stance
    slip = float(speed[ok].mean()) if ok.any() else None

    # Height / tilt of envs that never fell, after the settle period.
    walking = np.zeros_like(alive)
    walking[settle_steps:] = True
    walking &= ~fell[None, :]
    h, tilt = rec["height"][walking], rec["tilt_deg"][walking]
    stats = {}
    if h.size:
        stats = {
            "height_min": float(h.min()),
            "height_p0.1": float(np.percentile(h, 0.1)),
            "height_p1": float(np.percentile(h, 1)),
            "height_median": float(np.median(h)),
            "tilt_deg_max": float(tilt.max()),
            "tilt_deg_p99.9": float(np.percentile(tilt, 99.9)),
            "tilt_deg_median": float(np.median(tilt)),
        }
        would_fall = (
            (rec["height"] < candidate["min_trunk_height"]) | (rec["tilt_deg"] > candidate["max_tilt_deg"])
        ) & walking
        stats["candidate_rule_false_positive_rate"] = float(would_fall.any(axis=0)[~fell].mean())
    return {
        "fall_rate": float(fell.mean()),
        "stance_slip_m_per_s": slip,
        "stance_samples": int(ok.sum()),
        "walking_envs": int((~fell).sum()),
        **stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--mus", default=DEFAULT_MUS, help="comma-separated friction values")
    parser.add_argument("--envs_per_mu", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--vx", type=float, default=1.0)
    parser.add_argument("--candidate_min_height", type=float, default=0.15)
    parser.add_argument("--candidate_max_tilt_deg", type=float, default=60.0)
    args = parser.parse_args()

    env, policy, record = stock.load_run(args.run_dir)
    # Sampler is irrelevant here: every env is reset at an explicit mu.
    venv = friction.FrictionVmapWrapper(env, RegionSampler(low=0.0, high=10.0))
    mus = [float(m) for m in args.mus.split(",")]
    n_steps = int(round(args.seconds / env.dt))
    settle = int(round(2.0 / env.dt))
    candidate = {"min_trunk_height": args.candidate_min_height, "max_tilt_deg": args.candidate_max_tilt_deg}
    rollout = make_rollout(venv, policy, n_steps)

    per_mu = {}
    for i, mu in enumerate(mus):
        keys = jax.random.split(jax.random.PRNGKey(1000 + i), args.envs_per_mu)
        state = venv.reset_at(keys, jp.full((args.envs_per_mu,), mu))
        state = go1.set_fixed_command(state, args.vx)
        rec = jax.tree_util.tree_map(np.asarray, rollout(state))
        per_mu[f"{mu:g}"] = summarize(rec, env.dt, settle, candidate)
        r = per_mu[f"{mu:g}"]
        print(f"mu {mu:4.2f}  falls {r['fall_rate']:.2f}  slip {r['stance_slip_m_per_s'] or float('nan'):.4f} m/s")

    slips = [per_mu[f"{m:g}"]["stance_slip_m_per_s"] for m in sorted(mus)]
    monotonic = all(a is not None and b is not None and a >= b for a, b in zip(slips[:-1], slips[1:]))
    report = {
        "run_dir": str(args.run_dir),
        "run_name": record["run_cfg"].get("run_name"),
        "fall_rule": record["run_cfg"].get("fall", {"rule": "stock"}),
        "device": str(jax.devices()[0]),
        "command_vx": args.vx,
        "seconds": args.seconds,
        "envs_per_mu": args.envs_per_mu,
        "candidate_rule": candidate,
        "slip_monotonic_decreasing_in_mu": monotonic,
        "per_mu": per_mu,
    }
    out = Path(args.run_dir) / "m1_env_checks.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"slip monotonic in mu: {monotonic}\nwrote {out}")


if __name__ == "__main__":
    main()
