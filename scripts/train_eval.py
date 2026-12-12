"""Train a run, then evaluate it, in one job (fix experiments, docs/06 Q40): the evaluation runs on the same
GPU model as every other evaluation it is compared with, without a second submit.

    python scripts/train_eval.py --config configs/rma_friction_teacher_rho1.json --seed 0 \
        --run_dir out/rma_friction_teacher_rho1_s0 --eval_dir out/rma_friction_teacher_rho1_s0_eval

Training always resumes (a resubmitted job continues); the evaluation is skipped when its summary exists.
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


def run(cmd) -> None:
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    code = subprocess.call(cmd)
    if code:
        raise SystemExit(f"failed with exit code {code}: {' '.join(cmd)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--tiny", action="store_true", help="plumbing check: train.py --tiny")
    p.add_argument("--eval_args", default="", help='extra m3_eval.py arguments, "=" form: --eval_args="--seconds 2"')
    args = p.parse_args()
    run([sys.executable, "scripts/train.py", "--config", args.config, "--seed", args.seed, "--run_dir", args.run_dir,
         "--resume", *(["--tiny"] if args.tiny else [])])
    if (Path(args.eval_dir) / "summary.json").exists():
        print(f"{args.eval_dir} done already, skipping the evaluation")
        return
    run([sys.executable, "scripts/m3_eval.py", "--run_dir", args.run_dir, "--out_dir", args.eval_dir,
         *shlex.split(args.eval_args)])


if __name__ == "__main__":
    main()
