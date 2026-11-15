"""M0: train the stock Go1 joystick policy.

    python scripts/m0_train_stock.py --config configs/m0_stock_go1.json --run_dir runs/m0_stock_go1
    # quick plumbing check (CPU/Mac, minutes):
    python scripts/m0_train_stock.py --config configs/m0_stock_go1.json --run_dir runs/tiny --tiny
"""

import argparse
import json

from drdiag.train import stock

# Small enough to finish on a laptop CPU; only checks that the code path runs.
TINY_PPO_OVERRIDES = {
    "num_timesteps": 20_000,
    "num_envs": 32,
    "num_eval_envs": 8,
    "batch_size": 16,
    "num_minibatches": 4,
    "num_evals": 2,
    "episode_length": 100,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--tiny", action="store_true", help="plumbing check with a tiny budget")
    args = parser.parse_args()

    with open(args.config) as f:
        run_cfg = json.load(f)
    if args.tiny:
        run_cfg["ppo_overrides"] = {**run_cfg.get("ppo_overrides", {}), **TINY_PPO_OVERRIDES}
        run_cfg["run_name"] += "_tiny"
    stock.train(run_cfg, args.run_dir)


if __name__ == "__main__":
    main()
