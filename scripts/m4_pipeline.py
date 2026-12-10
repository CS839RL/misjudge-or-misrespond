"""The whole M4 chain for one trained run, in one process tree on one GPU (CHTC job or a Colab cell):

    eval              fall collection (m3_eval.py)                            -> OUT/eval/
    probe             activations + ridge probes (probe_run.py)               -> OUT/probe/
    decode            decodability on value subsets (decode_check.py)        -> OUT/probe/decode_*.csv
    patch             set-reading patches, probe + mean-difference (patch_run.py) -> OUT/patch/
    diagnose          per-fall diagnosis along the probe direction            -> OUT/diagnose/
    diagnose_meandiff per-fall diagnosis along the mean-difference direction  -> OUT/diagnose_meandiff/
    summary           m4_summary.py                                           -> OUT/summary.txt

Falls are collected and replayed in the same job, so on the same GPU model (CLAUDE.md §7). Each step
runs as its own process (every script sets the replay XLA flags itself, 06 Q27) and is skipped when
its output exists, so a resubmitted job continues where the last one stopped. Stops at the first
failing step (exit code 1 from eval or a diagnosis = INVALID replays: a determinism bug, stop).

    python scripts/m4_pipeline.py --run_dir RUN --out_dir OUT
    python scripts/m4_pipeline.py --run_dir RUN --out_dir OUT --steps diagnose,summary --force

Patch recipients / targets and decode ranges come from, in order: the command line, the run config's
optional "m4" section ({"recipients": "3,7.95", "targets": "...", "decode_ranges": "0:7.5,7.5:15"}),
the friction settings of docs/06 Q28 (recipients μ 0.2 / 0.45, decode ranges 0–0.45 and 0.45–0.8).
An RMA student inherits its teacher's run config, so the teacher config's "m4" section applies to it.
"""

import argparse
import json
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

FRICTION_DEFAULTS = {"recipients": "0.2,0.45", "targets": "0.14,0.2,0.3,0.45,0.6", "decode_ranges": "0:0.45,0.45:0.8"}
STEPS = ("eval", "probe", "decode", "patch", "diagnose", "diagnose_meandiff", "summary")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True, help="holds config.json and params.pkl")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--steps", default=",".join(STEPS))
    p.add_argument("--force", action="store_true", help="rerun the listed steps even if their output exists")
    p.add_argument("--recipients")
    p.add_argument("--targets")
    p.add_argument("--patch_random", type=int, default=20)
    p.add_argument("--max_envs", type=int, default=6144, help="patch_run envs per batch")
    p.add_argument("--decode_ranges")
    p.add_argument("--diag_random", type=int, default=10)
    p.add_argument("--diag_deltas", default="0.5,1.0")
    p.add_argument("--layers", help="layers to patch / diagnose (default input,h0,h1,h2; RMA student: z,a1,h0,h1,h2)")
    p.add_argument("--extra", action="append", default=[], metavar="STEP=ARGS",
                   help='extra arguments for one step\'s script, e.g. --extra "patch=--envs 8 --seconds 4" (repeatable)')
    args = p.parse_args()

    run, out = Path(args.run_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(run / "config.json", out / "config.json")
    cfg = json.loads((run / "config.json").read_text())["run_cfg"]
    m4_cfg = cfg.get("m4", {})
    for name, friction_default in FRICTION_DEFAULTS.items():
        if getattr(args, name) is None:
            setattr(args, name, str(m4_cfg.get(name, friction_default)))
    print(f"recipients {args.recipients} | targets {args.targets} | decode ranges {args.decode_ranges}", flush=True)
    values = ",".join(str(v) for v in cfg["eval"]["values"])
    ranges = [r.split(":") for r in args.decode_ranges.split(",") if r]
    py = [sys.executable]
    kind = json.loads((run / "config.json").read_text())["run_cfg"].get("ppo_overrides", {}).get(
        "network_factory", {}).get("policy_kind", "mlp")
    layers = args.layers or ("z,a1,h0,h1,h2" if kind == "rma_student" else "input,h0,h1,h2")
    decode_layers = "a0,a1,z,input,h0,h1,h2,logits" if kind == "rma_student" else "input,h0,h1,h2,logits"
    diag = ["--n_random", str(args.diag_random), "--deltas_s", args.diag_deltas, "--layers", layers]

    plan = {
        "eval": ([py + ["scripts/m3_eval.py", "--run_dir", run, "--out_dir", out / "eval"]],
                 [out / "eval" / "summary.json"]),
        "probe": ([py + ["scripts/probe_run.py", "--run_dir", run, "--out_dir", out / "probe", "--values", values]],
                  [out / "probe" / "probes.npz", out / "probe" / "activations.npz"]),
        "decode": ([py + ["scripts/decode_check.py", "--run_dir", run, "--probe_dir", out / "probe",
                          "--min_value", lo, "--max_value", hi, "--layers", decode_layers] for lo, hi in ranges],
                   [out / "probe" / f"decode_{float(lo):g}_{float(hi):g}.csv" for lo, hi in ranges]),
        "patch": ([py + ["scripts/patch_run.py", "--run_dir", run, "--probe_dir", out / "probe", "--out_dir", out / "patch",
                         "--recipients", args.recipients, "--targets", args.targets, "--directions", "probe,meandiff",
                         "--n_random", str(args.patch_random), "--max_envs", str(args.max_envs), "--layers", layers]],
                  [out / "patch" / "patch_pooled.csv"]),
        **{name: ([py + ["scripts/m4_diagnose.py", "--run_dir", run, "--eval_dir", out / "eval", "--probe_dir",
                         out / "probe", "--out_dir", out / name, "--direction", direction] + diag],
                  [out / name / "paired_saves.csv"])
           for name, direction in (("diagnose", "probe"), ("diagnose_meandiff", "meandiff"))},
        "summary": ([py + ["scripts/m4_summary.py", out, "--write", out / "summary.txt"]], [out / "summary.txt"]),
    }
    for item in args.extra:
        step, _, extra = item.partition("=")
        if step not in plan:
            raise SystemExit(f"--extra {item!r}: unknown step {step!r}")
        plan[step] = ([cmd + shlex.split(extra) for cmd in plan[step][0]], plan[step][1])
    steps = [s for s in args.steps.split(",") if s]
    unknown = set(steps) - set(STEPS)
    if unknown:
        raise SystemExit(f"unknown steps {sorted(unknown)}; choose from {STEPS}")

    log_path = out / "pipeline.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {"steps": {}}
    for step in steps:
        cmds, outputs = plan[step]
        if not args.force and all(Path(o).exists() for o in outputs):
            print(f"=== {step}: done already, skipping", flush=True)
            continue
        print(f"\n=== {step}", flush=True)
        t0 = time.monotonic()
        for cmd in cmds:
            cmd = [str(c) for c in cmd]
            print("$", " ".join(cmd), flush=True)
            code = subprocess.call(cmd)
            if code:
                log["steps"][step] = {"exit_code": code, "wall_s": round(time.monotonic() - t0)}
                log_path.write_text(json.dumps(log, indent=2))
                raise SystemExit(f"step {step} failed with exit code {code}; stopping (see the output above)")
        log["steps"][step] = {"exit_code": 0, "wall_s": round(time.monotonic() - t0)}
        log_path.write_text(json.dumps(log, indent=2))
        print(f"=== {step}: {time.monotonic() - t0:.0f} s", flush=True)
    print(f"\nall steps done; results in {out}")


if __name__ == "__main__":
    main()
