"""Probe-direction patching on a trained run (docs/03 §5, step 1 of H2): set the probe reading at a
layer to a target value every step, with the true property held fixed, and measure how far the gait
and the actions move toward those of a robot that really has the target value. Random directions
moved by the same amount every step are the control.

Needs the run's probes first:   python scripts/probe_run.py --run_dir runs/payload_h1_s0
Then:                           python scripts/patch_run.py --run_dir runs/payload_h1_s0

Defaults come from the run's training range: recipients at 20% and 53% of the range, targets at six
evenly spaced values across it, layers input/h0/h1/h2, 5 random directions, 32 envs per condition,
8 s, fixed forward command 1 m/s.

Writes to <run_dir>/patch/ (or --out_dir):
    patch_episodes.parquet  one row per episode: condition, gait features, mean actions, probe readings
    patch_effects.csv       per (layer, kind, direction, recipient, target): gait/action effect, falls
    patch_summary.csv       per (layer, target): probe effect vs random (mean, |max|)
"""

import argparse
import time
from pathlib import Path

import numpy as np

from drdiag.analysis import patching, probes, record
from drdiag.train import stock


def _floats(s: str | None):
    return tuple(float(v) for v in s.split(",")) if s else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--probe_dir", help="default: <run_dir>/probe")
    p.add_argument("--out_dir", help="default: <run_dir>/patch")
    p.add_argument("--layers", default="input,h0,h1,h2")
    p.add_argument("--recipients", help="true property values held fixed (comma-separated)")
    p.add_argument("--targets", help="probe readings to set (comma-separated)")
    p.add_argument("--n_random", type=int, default=5)
    p.add_argument("--envs", type=int, default=32)
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--settle", type=float, default=1.0)
    p.add_argument("--commands", choices=["fixed", "random"], default="fixed")
    p.add_argument("--vx", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    out = Path(args.out_dir or run_dir / "patch")
    out.mkdir(parents=True, exist_ok=True)
    env, networks, params, run_record = stock.load_networks(run_dir)
    run_cfg = run_record["run_cfg"]
    probe_path = Path(args.probe_dir or run_dir / "probe") / "probes.npz"
    probes_by_layer = probes.load_probes(probe_path)

    sampler = record.property_eval(run_cfg, env).sampler
    span = sampler.high - sampler.low
    recipients = _floats(args.recipients) or tuple(
        round(sampler.low + f * span, 2) for f in (0.2, 0.53)
    )
    targets = _floats(args.targets) or tuple(np.round(np.linspace(sampler.low, sampler.high, 6), 2).tolist())
    grid = patching.PatchGrid(
        layers=tuple(args.layers.split(",")), recipients=recipients, targets=targets, n_random=args.n_random,
        envs=args.envs, seconds=args.seconds, settle_s=args.settle, commands=args.commands, vx=args.vx,
        seed=args.seed,
    )
    print(f"recipients {recipients}  targets {targets}  layers {grid.layers}  probes from {probe_path}")

    t0 = time.monotonic()
    eps = patching.run_patching(networks, params, run_cfg, env, probes_by_layer, grid)
    eps.to_parquet(out / "patch_episodes.parquet")
    eff = patching.effects(eps)
    eff.to_csv(out / "patch_effects.csv", index=False)
    summ = patching.summarize(eff)
    summ.to_csv(out / "patch_summary.csv", index=False)
    print(f"{len(eps)} episodes ({time.monotonic() - t0:.0f} s)\n")

    cols = ["target", "gait_effect", "random_mean_gait_effect", "random_absmax_gait_effect",
            "action_effect", "random_mean_action_effect", "random_absmax_action_effect", "fall_rate"]
    for layer in grid.layers:
        print(f"[{layer}]  effect = fraction of the way to a robot that really carries the target (1 = all the way)")
        print(summ[summ.layer == layer][cols].round(2).to_string(index=False))
        reads = eff[(eff.layer == layer) & (eff.kind == "probe")]
        read_cols = [c for c in reads.columns if c.startswith("read/")]
        if read_cols:
            r = reads.groupby("target")[read_cols].mean().round(2)
            print("  probe readings during the probe patch (patched layer should equal the target):")
            print("  " + r.to_string().replace("\n", "\n  "))
        print()
    ref = eps[eps.kind == "none"].groupby("recipient")[list(patching.GAIT_FEATURES) + ["fell"]].mean().round(3)
    print("unpatched robots at each true value (the references):")
    print(ref.to_string())
    print(f"\nwrote {out}/patch_episodes.parquet, patch_effects.csv, patch_summary.csv")


if __name__ == "__main__":
    main()
