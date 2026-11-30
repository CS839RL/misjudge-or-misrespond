"""Train a policy from a run config (any milestone).

    python scripts/train.py --config configs/m3_friction_h15.json --seed 1 --run_dir runs/m3_friction_h15_s1
    # job got cut off: continue from the newest checkpoint in the run dir
    python scripts/train.py --config configs/m3_friction_h15.json --seed 1 --run_dir runs/m3_friction_h15_s1 --resume
    # plumbing check on a laptop CPU (~1 min; doesn't learn)
    python scripts/train.py --config configs/m3_friction_h15.json --run_dir runs/tiny --tiny

`--seed` overrides the config's seed (the saved config.json records the seed actually used).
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
    parser.add_argument("--seed", type=int, help="overrides the config's seed")
    parser.add_argument("--resume", action="store_true", help="continue from the newest checkpoint in run_dir")
    parser.add_argument("--tiny", action="store_true", help="plumbing check with a tiny budget")
    args = parser.parse_args()

    with open(args.config) as f:
        run_cfg = json.load(f)
    if args.seed is not None:
        run_cfg["seed"] = args.seed
    if args.tiny:
        run_cfg["ppo_overrides"] = {**run_cfg.get("ppo_overrides", {}), **TINY_PPO_OVERRIDES}
        run_cfg["run_name"] += "_tiny"
    stock.train(run_cfg, args.run_dir, resume=args.resume)


if __name__ == "__main__":
    main()
