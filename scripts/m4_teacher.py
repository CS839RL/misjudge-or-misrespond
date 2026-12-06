"""Recoverability check (docs/03 §6 step 2): run a privileged teacher from every saved fall State of
a student run, then split the student's A_FAILS labels into UNRECOVERABLE / MISRESPONSE_CANDIDATE.

Needs the student's fall States (scripts/m3_eval.py) and, for the labels, its diagnosis
(scripts/m4_diagnose.py). The teacher is a separately trained run with
"obs": {"history_len": 1, "privileged": true} (e.g. configs/payload_teacher.json). The teacher is
a different program, so it does not have to run on the GPU model the falls were collected on.

    python scripts/m4_teacher.py --run_dir runs/payload_h15_s0 --teacher_dir runs/payload_teacher_s0

Writes to <run_dir>/diagnose/ (or --out_dir):
    teacher.parquet              one row per (fall, Δ): did the teacher fall, when
    labels_teacher.parquet       diagnose.label with the teacher split (if outcomes.parquet exists)
    label_shares_teacher.csv
"""

from drdiag import xla_flags

xla_flags.set_replay_flags()  # same flags as collection; not needed for bitwise match, but one setup everywhere

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from drdiag.analysis import diagnose  # noqa: E402
from drdiag.train import stock  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True, help="student run")
    p.add_argument("--teacher_dir", required=True, help="privileged teacher run")
    p.add_argument("--eval_dir", help="default: <run_dir>/eval")
    p.add_argument("--out_dir", help="default: <run_dir>/diagnose")
    p.add_argument("--extra_s", type=float, default=2.0, help="replay this long past the recorded fall (as m4_diagnose)")
    p.add_argument("--deltas_s", help="comma-separated subset of the collected Δ (default: all)")
    p.add_argument("--regions", default="rare,hole,beyond,common")
    p.add_argument("--max_random_saves", type=int, default=1, help="as m4_diagnose, for the re-labelling")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    eval_dir = Path(args.eval_dir or run_dir / "eval")
    out = Path(args.out_dir or run_dir / "diagnose")
    out.mkdir(parents=True, exist_ok=True)
    student_record = json.loads((run_dir / "config.json").read_text())
    t_env, t_networks, t_params, t_record = stock.load_networks(args.teacher_dir)
    settings = diagnose.Settings(
        extra_s=args.extra_s, regions=tuple(args.regions.split(",")),
        deltas_s=tuple(float(d) for d in args.deltas_s.split(",")) if args.deltas_s else None,
    )

    t0 = time.monotonic()
    teacher = diagnose.teacher_check(t_env, t_networks, t_params, t_record, eval_dir, student_record, settings)
    teacher.to_parquet(out / "teacher.parquet", index=False)
    print(f"\n{len(teacher)} (fall, Δ) in {time.monotonic() - t0:.0f} s; teacher {t_record['run_cfg']['run_name']} "
          f"trained on {t_record['run_cfg']['domain_randomization']['train_range']}")
    if not teacher["teacher_in_range"].all():
        print(f"warning: {int((~teacher['teacher_in_range']).sum())} falls lie outside the teacher's training range")
    surv = teacher.assign(survived=~teacher["fell"]).groupby(["region", "delta_s"])["survived"].agg(["size", "mean"])
    print("\nteacher survival per region / Δ:")
    print(surv.round(3).to_string())
    by_value = teacher.assign(survived=~teacher["fell"]).groupby(["value", "delta_s"])["survived"].mean().unstack()
    print("\nteacher survival per payload value (rows) / Δ (columns):")
    print(by_value.round(2).to_string())

    outcomes_path = out / "outcomes.parquet"
    if not outcomes_path.exists():
        print(f"\nno {outcomes_path}: run m4_diagnose.py to get labels; wrote {out}/teacher.parquet")
        return
    outcomes = pd.read_parquet(outcomes_path)
    layers = [l for l in outcomes["layer"].unique() if l != "none"]
    labels = pd.concat([diagnose.label(outcomes, l, args.max_random_saves, teacher=teacher) for l in layers],
                       ignore_index=True)
    labels.to_parquet(out / "labels_teacher.parquet", index=False)
    shares = diagnose.label_shares(labels)
    shares.to_csv(out / "label_shares_teacher.csv", index=False)
    print("\nlabel shares per layer / region / Δ, with the teacher split:")
    print(shares.to_string(index=False))
    print(f"\nwrote {out}/teacher.parquet, labels_teacher.parquet, label_shares_teacher.csv")


if __name__ == "__main__":
    main()
