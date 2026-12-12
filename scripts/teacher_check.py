"""Privileged-teacher recoverability for a run's saved falls (diagnose.rma_teacher_check; docs/06 Q38).

From every saved fall State (Δ before the fall) the RMA teacher acts instead of the run's policy,
knowing the true property value. Teacher falls too -> UNRECOVERABLE at Δ (for this teacher);
teacher survives -> knowing the value would have been enough from that State.

    python scripts/teacher_check.py --teacher_dir out/rma_friction_teacher_s0 \
        --run_dir out/m3_friction_h15_s0 --eval_dir out/m3_friction_h15_s0_m4/eval \
        --out out/rma_friction_s0/teacher_check/m3_friction_h15_s0.parquet

Run it on the GPU model the falls were collected on (the States are loaded there).
"""

from drdiag import xla_flags

xla_flags.set_replay_flags()  # same program family as collection; harmless for the teacher

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

from drdiag.analysis import diagnose  # noqa: E402
from drdiag.train import stock  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher_dir", required=True)
    p.add_argument("--run_dir", required=True, help="the run whose falls are checked (config.json)")
    p.add_argument("--eval_dir", required=True, help="that run's evaluation (falls.parquet, states/)")
    p.add_argument("--out", required=True, help="output parquet")
    p.add_argument("--extra_s", type=float, default=2.0)
    p.add_argument("--deltas_s", help="comma-separated subset of Δ (default: all)")
    args = p.parse_args()

    env, _, _, record = stock.load_networks(args.run_dir)
    _, t_networks, t_params, t_record = stock.load_networks(args.teacher_dir)
    deltas = tuple(float(d) for d in args.deltas_s.split(",")) if args.deltas_s else None
    df = diagnose.rma_teacher_check(env, record, args.eval_dir, t_networks, t_params, t_record, args.extra_s, deltas_s=deltas)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    summ = df.groupby(["region", "delta_s"]).agg(falls=("teacher_fell", "size"),
                                                  teacher_survives=("teacher_fell", lambda f: 1 - f.mean()))
    print(summ.round(3).to_string())
    (out.with_suffix(".json")).write_text(json.dumps({"run": record["run_cfg"].get("run_name"), **vars(args)}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
