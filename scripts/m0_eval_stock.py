"""M0: does the stock policy walk, and is a rollout bitwise reproducible?

    python scripts/m0_eval_stock.py --run_dir runs/m0_stock_go1

Walking check: N envs, fixed forward command, deterministic (mean) action, T steps, no
auto-reset; reports fall rate (stock upside-down termination) and forward-velocity tracking.

Determinism smoke test (the real M2 tests come later):
  1. same initial state + keys, rolled out twice -> every leaf of the final State bitwise equal
  2. save the State at step k (device_get + pickle), restore it, roll out the rest -> bitwise
     equal to the uninterrupted rollout
Results go to <run_dir>/m0_eval.json together with the device the check ran on.
"""

import os

# Must be set before jax initialises its backend (docs/04 §Determinism).
if "--xla_gpu_deterministic_ops" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true").strip()

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
from pathlib import Path  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402

from drdiag.train import stock  # noqa: E402


def _set_fixed_command(state, vx: float):
    n = state.done.shape[0]
    info = dict(state.info)
    info["command"] = jp.tile(jp.array([vx, 0.0, 0.0]), (n, 1))
    info["steps_until_next_cmd"] = jp.full((n,), 10**8, dtype=jp.int32)
    return state.replace(info=info)


def make_rollout(env, policy, n_steps: int):
    v_step = jax.vmap(env.step)
    v_linvel = jax.vmap(env.get_local_linvel)
    act_key = jax.random.PRNGKey(0)  # unused by the deterministic policy, but required

    @jax.jit
    def rollout(state):
        def body(s, _):
            action, _ = policy(s.obs, act_key)
            s = v_step(s, action)
            return s, (s.done, v_linvel(s.data)[:, 0])

        return jax.lax.scan(body, state, None, length=n_steps)

    return rollout


def _bitwise_equal(tree_a, tree_b) -> tuple[bool, int]:
    leaves_a, leaves_b = jax.tree_util.tree_leaves(tree_a), jax.tree_util.tree_leaves(tree_b)
    mismatches = sum(
        np.asarray(a).tobytes() != np.asarray(b).tobytes() for a, b in zip(leaves_a, leaves_b, strict=True)
    )
    return mismatches == 0, int(mismatches)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--vx", type=float, default=1.0, help="forward velocity command, m/s")
    parser.add_argument("--save_step", type=int, default=100, help="k for the save/restore check")
    args = parser.parse_args()

    env, policy, _ = stock.load_run(args.run_dir)
    n_steps = int(round(args.seconds / env.dt))
    keys = jax.random.split(jax.random.PRNGKey(123), args.num_envs)
    state0 = _set_fixed_command(jax.jit(jax.vmap(env.reset))(keys), args.vx)

    # Walking check.
    rollout = make_rollout(env, policy, n_steps)
    final_a, (done, vx) = rollout(state0)
    done, vx = np.asarray(done), np.asarray(vx)
    fell = done.any(axis=0)
    first_fall = np.where(fell, done.argmax(axis=0), n_steps)
    alive = np.arange(n_steps)[:, None] < first_fall[None, :]
    settle = int(round(2.0 / env.dt))  # ignore the first 2 s while it accelerates
    vx_alive = vx[settle:][alive[settle:]]
    walk = {
        "num_envs": args.num_envs,
        "seconds": args.seconds,
        "command_vx": args.vx,
        "fall_rate": float(fell.mean()),
        "mean_time_to_fall_s_of_fallers": float(first_fall[fell].mean() * env.dt) if fell.any() else None,
        "mean_vx_after_2s": float(vx_alive.mean()) if vx_alive.size else None,
        "mean_abs_vx_error_after_2s": float(np.abs(vx_alive - args.vx).mean()) if vx_alive.size else None,
    }

    # Determinism 1: identical rollout twice.
    final_b, _ = rollout(state0)
    same_twice, n_mismatch_twice = _bitwise_equal(final_a, final_b)

    # Determinism 2: save at step k, restore from bytes, finish; compare to uninterrupted.
    k = args.save_step
    state_k, _ = make_rollout(env, policy, k)(state0)
    restored = jax.tree_util.tree_map(jp.asarray, pickle.loads(pickle.dumps(jax.device_get(state_k))))
    final_c, _ = make_rollout(env, policy, n_steps - k)(restored)
    same_restored, n_mismatch_restored = _bitwise_equal(final_a, final_c)

    report = {
        "device": str(jax.devices()[0]),
        "device_kind": jax.devices()[0].device_kind,
        "xla_flags": os.environ.get("XLA_FLAGS"),
        "walking": walk,
        "determinism": {
            "rollout_twice_bitwise_equal": same_twice,
            "rollout_twice_mismatched_leaves": n_mismatch_twice,
            "save_restore_bitwise_equal": same_restored,
            "save_restore_mismatched_leaves": n_mismatch_restored,
            "save_step": k,
        },
    }
    out = Path(args.run_dir) / "m0_eval.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
