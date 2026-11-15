"""M2: determinism checks on a GPU (Colab now, the CHTC diagnosis GPU model later).

    # trained policy (e.g. the M0 stock run on Drive)
    python scripts/m2_determinism.py --run_dir /content/drive/MyDrive/drdiag_runs/m0_stock_go1
    # no trained policy: random-init MLP-H with a run config's obs / fall settings
    python scripts/m2_determinism.py --config configs/m1_friction_h15.json --out results/m2_h15_init.json

Runs `drdiag.analysis.determinism.run_checks` (replay twice, no-op intervention at every layer,
intervention has an effect, save/load of State + params, fall replay) over a μ grid that includes
low friction so a trained policy actually falls. Writes a JSON report incl. the GPU model and
exits non-zero if any check fails.
"""

import os

# Must be set before jax initialises its backend (docs/04 §Determinism).
if "--xla_gpu_deterministic_ops" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true").strip()

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
from brax.training.acme import running_statistics, specs  # noqa: E402

from drdiag import provenance  # noqa: E402
from drdiag.analysis import determinism  # noqa: E402
from drdiag.envs import friction, go1  # noqa: E402
from drdiag.envs.samplers import RegionSampler  # noqa: E402
from drdiag.train import stock  # noqa: E402


def random_init(config_path: str, seed: int):
    run_cfg = json.loads(Path(config_path).read_text())
    env_cfg, ppo_cfg = stock.resolve_configs(run_cfg)
    env = go1.make_env(run_cfg["env_name"], env_cfg, run_cfg)
    networks = stock.make_networks(env, ppo_cfg)
    key = jax.random.PRNGKey(seed)
    spec = jax.tree_util.tree_map(
        lambda s: specs.Array(s, jp.float32), env.observation_size, is_leaf=lambda x: isinstance(x, tuple)
    )
    params = (running_statistics.init_state(spec), networks.policy_network.init(key), networks.value_network.init(key))
    return env, networks, params, {"run_cfg": run_cfg}


def main() -> None:
    parser = argparse.ArgumentParser()
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--run_dir", help="trained run (config.json + params.pkl)")
    src.add_argument("--config", help="run config; policy is randomly initialised")
    parser.add_argument("--out", help="report path (default <run_dir>/m2_determinism.json)")
    parser.add_argument("--mus", type=float, nargs="+", default=[0.05, 0.1, 0.15, 0.2, 0.4, 0.8, 1.2])
    parser.add_argument("--envs_per_mu", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument(
        "--save_seconds", type=float, help="save the State this far in (default 2 s trained, 0.2 s random init)"
    )
    parser.add_argument("--vx", type=float, default=1.0, help="fixed forward command, m/s")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.run_dir:
        env, networks, params, record = stock.load_networks(args.run_dir)
        out = Path(args.out or Path(args.run_dir) / "m2_determinism.json")
    else:
        env, networks, params, record = random_init(args.config, args.seed)
        out = Path(args.out or f"results/m2_determinism_{record['run_cfg']['run_name']}_init.json")

    venv = friction.FrictionVmapWrapper(env, RegionSampler(low=0.0, high=10.0))  # μ set explicitly below
    mus = jp.repeat(jp.asarray(args.mus, jp.float32), args.envs_per_mu)
    keys = jax.random.split(jax.random.PRNGKey(args.seed), mus.shape[0])
    state0 = go1.set_fixed_command(jax.jit(venv.reset_at)(keys, mus), args.vx)
    num_steps = int(round(args.seconds / env.dt))
    save_seconds = args.save_seconds if args.save_seconds is not None else (2.0 if args.run_dir else 0.2)
    save_step = int(round(save_seconds / env.dt))

    t0 = time.monotonic()
    report = {}
    for deterministic in (True, False):
        name = "mean_action" if deterministic else "sampled_action"
        report[name] = determinism.run_checks(
            venv, networks, params, state0, num_steps, save_step, deterministic=deterministic
        )
        print(f"{name}: all_ok={report[name]['all_ok']}  fall_replay={report[name]['fall_replay']}")
    report = {
        "source": args.run_dir or args.config,
        "policy": "trained" if args.run_dir else "random_init",
        "device": str(jax.devices()[0]),
        "device_kind": provenance.device_kind(),
        "xla_flags": os.environ.get("XLA_FLAGS"),
        "versions": provenance.versions(),
        "git_commit": provenance.git_commit(),
        "mus": args.mus,
        "envs_per_mu": args.envs_per_mu,
        "wall_s": round(time.monotonic() - t0, 1),
        "all_ok": all(r["all_ok"] for r in report.values()),
        **report,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("device_kind", "all_ok", "wall_s")}, indent=2))
    print(f"wrote {out}")
    sys.exit(0 if report["all_ok"] else 1)


if __name__ == "__main__":
    main()
