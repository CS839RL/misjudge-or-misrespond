"""M3: evaluation sweep over the property grid + fall collection for a trained run.

    python scripts/m3_eval.py --run_dir runs/m3_friction_h15_s0                 # settings from the config's "eval" section
    python scripts/m3_eval.py --run_dir runs/tiny --episodes_per_value 4 --seconds 3   # CPU plumbing check

Writes to --out_dir (default <run_dir>/eval/):
  episodes.parquet   one row per episode (value, region, fell, time to fall, tracking error, ...)
  falls.parquet      one row per (fall, Δ): saved State file, replay_reproduced (False = INVALID)
  states/*.pkl       simulator States Δ before each fall (whole batches; drdiag.envs.state_io)
  summary.json       fall rate per value and region, INVALID count, settings, GPU, commit
Fall collection for diagnosis must run on the one fixed CHTC GPU model (CLAUDE.md §7).
"""

import os

# Must be set before jax initialises its backend (docs/04 §Determinism).
from drdiag import xla_flags  # noqa: E402

xla_flags.set_replay_flags()  # deterministic ops + no autotuning (06 Q27)

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from drdiag.analysis import evaluate  # noqa: E402
from drdiag.train import stock  # noqa: E402

DEFAULTS = {"episodes_per_value": 64, "seconds": 20.0, "commands": "random", "deltas_s": [0.25, 0.5, 1.0]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--out_dir", help="default <run_dir>/eval")
    parser.add_argument("--values", type=float, nargs="+", help="property values (default: config eval.values)")
    parser.add_argument("--episodes_per_value", type=int)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--commands", choices=["random", "fixed"])
    parser.add_argument("--vx", type=float, default=1.0, help="forward command when --commands fixed")
    parser.add_argument("--deltas_s", type=float, nargs="+")
    parser.add_argument("--batch_size", type=int, default=2048, help="envs per rollout batch")
    parser.add_argument("--seed", type=int, default=0, help="evaluation seed (episode keys)")
    parser.add_argument("--z_offset", type=float, default=0.0,
                        help="RMA student: add this to the estimate z at every step (pessimistic estimate, 06 Q36)")
    args = parser.parse_args()

    env, networks, params, record = stock.load_networks(args.run_dir)
    cfg = {**DEFAULTS, **record["run_cfg"].get("eval", {})}
    for k in ("values", "episodes_per_value", "seconds", "commands", "deltas_s"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    if "values" not in cfg:
        sys.exit("no property values: give --values or an eval.values section in the run config")

    out_dir = Path(args.out_dir or Path(args.run_dir) / "eval")
    layer_offset = None
    if args.z_offset:
        est = getattr(networks.policy_network, "estimate_layer", None)
        if est is None:
            sys.exit("--z_offset needs a policy with an explicit estimate layer (an RMA student)")
        layer_offset = (est, args.z_offset)
    evaluate.evaluate(
        env, networks, params, record, out_dir,
        values=cfg["values"], episodes_per_value=cfg["episodes_per_value"], seconds=cfg["seconds"],
        deltas_s=cfg["deltas_s"], commands=cfg["commands"], vx=args.vx, batch_size=args.batch_size, seed=args.seed,
        layer_offset=layer_offset,
    )
    summary = json.loads((out_dir / "summary.json").read_text())
    print(f"\n{summary['run_id']} on {summary['device_kind']} ({summary['wall_s']} s)")
    print(f"{'value':>7} {'region':>7} {'falls':>9} {'rate':>6} {'track err':>9}")
    for v, row in summary["fall_rate_by_value"].items():
        print(f"{v:>7} {row['region']:>7} {row['falls']:>4}/{row['episodes']:<4} {row['fall_rate']:6.2f} {row['tracking_err_mps']:9.3f}")
    for r, row in summary["fall_rate_by_region"].items():
        print(f"region {r:>7}: {row['falls']}/{row['episodes']} = {row['fall_rate']:.2f}")
    print(f"fall states saved: {summary['fall_states']}, replays reproduced: {summary['replays_reproduced']}, "
          f"INVALID: {summary['invalid_replays']}")
    print(f"wrote {out_dir}")
    sys.exit(1 if summary["invalid_replays"] else 0)


if __name__ == "__main__":
    main()
