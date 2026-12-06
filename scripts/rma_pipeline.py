"""RMA chain for one seed, in one job (docs/06 Q33): adaptation module from a trained teacher, the whole
M4 chain on the student, and the privileged-teacher check on the matching MLP runs' falls.

    adapt          scripts/rma_adapt.py                          -> OUT/student/ (config.json, params.pkl)
    m4             scripts/m4_pipeline.py on the student         -> OUT/student_m4/
    teacher_check  scripts/teacher_check.py per --mlp_runs run   -> OUT/teacher_check/<run>.parquet

    python scripts/rma_pipeline.py --teacher_dir out/rma_friction_teacher_s0 --out_dir out/rma_friction_s0 \
        --mlp_runs out/m3_friction_h15_s0,out/m3_friction_h1_s0

Pass extra arguments with "=" (they start with "--"): --adapt_args="--iters 4" --m4_args="--diag_random 5".
A step is skipped when its output exists (resubmitted jobs continue). An MLP run's falls are read
from <run>_m4/eval (what m4_pipeline.py wrote) unless --mlp_eval_suffix says otherwise.
"""

import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path


def run(cmd) -> None:
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    code = subprocess.call(cmd)
    if code:
        raise SystemExit(f"failed with exit code {code}: {' '.join(cmd)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--mlp_runs", default="", help="comma-separated MLP run dirs whose falls the teacher replays")
    p.add_argument("--mlp_eval_suffix", default="_m4/eval")
    p.add_argument("--adapt_args", default="", help="extra arguments for rma_adapt.py")
    p.add_argument("--m4_args", default="", help="extra arguments for m4_pipeline.py")
    p.add_argument("--teacher_args", default="", help="extra arguments for teacher_check.py")
    args = p.parse_args()

    out = Path(args.out_dir)
    student, m4 = out / "student", out / "student_m4"
    py = sys.executable
    t0 = time.monotonic()

    print("\n=== adapt", flush=True)
    if (student / "params.pkl").exists():
        print("done already, skipping")
    else:
        run([py, "scripts/rma_adapt.py", "--teacher_dir", args.teacher_dir, "--out_dir", student,
             *shlex.split(args.adapt_args)])

    print(f"\n=== m4 on the student ({time.monotonic() - t0:.0f} s)", flush=True)
    run([py, "scripts/m4_pipeline.py", "--run_dir", student, "--out_dir", m4, *shlex.split(args.m4_args)])

    for r in [Path(x) for x in args.mlp_runs.split(",") if x]:
        dest = out / "teacher_check" / f"{r.name}.parquet"
        print(f"\n=== teacher_check {r.name} ({time.monotonic() - t0:.0f} s)", flush=True)
        if dest.exists():
            print("done already, skipping")
            continue
        eval_dir = Path(str(r) + args.mlp_eval_suffix)
        if not (eval_dir / "falls.parquet").exists():
            print(f"no {eval_dir}/falls.parquet: skipping")
            continue
        run([py, "scripts/teacher_check.py", "--teacher_dir", args.teacher_dir, "--run_dir", r,
             "--eval_dir", eval_dir, "--out", dest, *shlex.split(args.teacher_args)])
    print(f"\nall done in {time.monotonic() - t0:.0f} s; results in {out}")


if __name__ == "__main__":
    main()
