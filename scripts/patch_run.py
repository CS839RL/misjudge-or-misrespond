"""Probe-direction patching on a trained run (docs/03 §5, step 1 of H2): set the probe reading at a
layer to a target value every step, with the true property held fixed, and measure how far the gait
and the actions move toward those of a robot that really has the target value. Random directions
moved by the same amount every step are the control.

Needs the run's probes first:   python scripts/probe_run.py --run_dir runs/payload_h1_s0
Then:                           python scripts/patch_run.py --run_dir runs/payload_h1_s0

Defaults come from the run's training range: recipients at 20% and 53% of the range, targets at six
evenly spaced values across it, layers input/h0/h1/h2, two directions (the probe direction and the
mean-difference direction, each with 20 matched-size random controls), 32 envs per condition, 8 s,
fixed forward command 1 m/s. The mean-difference direction is computed from the probing dataset
(<probe_dir>/activations.npz), so run probe_run.py without --no_save_acts first.

Each patch also records the Mahalanobis distance of the patched layer from training-like
activations (Ledoit-Wolf, fitted on the probing dataset), so a "win" can be told apart from an
extreme push. The summary reports the specific effect (effect minus the random controls' mean), a
rank test against the random controls (p_random) and whether the direction beats every control.

The headline is the ACTION effect pooled over targets, with a 95% bootstrap interval: the patch
changes what the policy believes, not the real property, so for payload the gait can move away from
a truly heavier robot's while the actions move toward its actions (see analysis/patching.py).

Writes to <run_dir>/patch/ (or --out_dir):
    patch_episodes.parquet  one row per episode: condition, gait features, mean actions, probe readings
    patch_pooled.csv        per (layer, kind, direction k, measure): pooled effect and interval
    patch_summary.csv       per (layer, direction, measure): effect, interval, matched random controls
    patch_effects.csv       per (layer, kind, k, recipient, target): per-target effects and feature deltas
    directions.npz          the mean-difference directions β per layer
"""

import argparse
import time
from pathlib import Path

import numpy as np

from drdiag.analysis import diagnose, patching, probes, record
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
    p.add_argument("--n_random", type=int, default=20)
    p.add_argument("--max_envs", type=int, default=6144, help="envs per rollout batch (lower on small GPUs)")
    p.add_argument("--no_ood", action="store_true", help="skip the Mahalanobis distance")
    p.add_argument("--envs", type=int, default=32)
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--settle", type=float, default=1.0)
    p.add_argument("--commands", choices=["fixed", "random"], default="fixed")
    p.add_argument("--vx", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--directions", default="probe,meandiff", help="comma-separated: probe, meandiff")
    p.add_argument("--n_boot", type=int, default=200)
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    out = Path(args.out_dir or run_dir / "patch")
    out.mkdir(parents=True, exist_ok=True)
    env, networks, params, run_record = stock.load_networks(run_dir)
    run_cfg = run_record["run_cfg"]
    probe_dir = Path(args.probe_dir or run_dir / "probe")
    probe_path = probe_dir / "probes.npz"
    probes_by_layer = probes.load_probes(probe_path)
    directions = tuple(args.directions.split(","))
    layers = tuple(args.layers.split(","))

    sampler = record.property_eval(run_cfg, env).sampler
    span = sampler.high - sampler.low
    recipients = _floats(args.recipients) or tuple(
        round(sampler.low + f * span, 2) for f in (0.2, 0.53)
    )
    targets = _floats(args.targets) or tuple(np.round(np.linspace(sampler.low, sampler.high, 6), 2).tolist())
    grid = patching.PatchGrid(
        layers=layers, recipients=recipients, targets=targets, n_random=args.n_random,
        envs=args.envs, seconds=args.seconds, settle_s=args.settle, commands=args.commands, vx=args.vx,
        seed=args.seed, directions=directions, max_envs=args.max_envs,
    )
    print(f"recipients {recipients}  targets {targets}  layers {layers}  directions {directions}")

    meandiff, ood_params, ds = None, None, None
    acts_path = probe_dir / "activations.npz"
    if "meandiff" in directions or not args.no_ood:
        if not acts_path.exists():
            raise SystemExit(f"no {acts_path}: re-run probe_run.py without --no_save_acts (or pass --no_ood "
                             "and --directions probe)")
        ds = record.ActivationDataset.load(acts_path)
    if not args.no_ood:
        ood = diagnose.OODScorer.from_dataset(acts_path, layers)
        ood_params = ood.params
        print("unpatched p99 Mahalanobis (probing data): " + "  ".join(f"{l} {v:.1f}" for l, v in ood.p99.items()))
    if "meandiff" in directions:
        in_range = ds.meta["region"].to_numpy() != "beyond"
        meandiff = {l: patching.mean_difference_direction(ds.acts[l][in_range], ds.meta["value"].to_numpy()[in_range])
                    for l in layers}
        np.savez(out / "directions.npz", **{f"{l}__beta": b for l, b in meandiff.items()})
        print("cosine(probe direction, mean-difference direction): " + "  ".join(
            f"{l} {float(probes_by_layer[l].w @ b / (np.linalg.norm(probes_by_layer[l].w) * np.linalg.norm(b))):+.2f}"
            for l, b in meandiff.items()))

    t0 = time.monotonic()
    eps = patching.run_patching(networks, params, run_cfg, env, probes_by_layer, grid, meandiff=meandiff,
                                ood_params=ood_params)
    eps.to_parquet(out / "patch_episodes.parquet")
    eff = patching.effects(eps)
    eff.to_csv(out / "patch_effects.csv", index=False)
    pooled = patching.pooled_effects(eps, n_boot=args.n_boot, seed=args.seed)
    pooled.to_csv(out / "patch_pooled.csv", index=False)
    summ = patching.summarize(pooled, eps)
    summ.to_csv(out / "patch_summary.csv", index=False)
    print(f"{len(eps)} episodes ({time.monotonic() - t0:.0f} s)\n")

    print("Pooled effect: fraction of the way to a robot that really has the target value (1 = all the way),")
    print("95% interval over robots; random = the direction's matched-size random controls (mean, largest |.|);")
    print("specific = effect - random mean; p_random = rank against the controls; beats_all = above every |control|;")
    print("mahal = median Mahalanobis distance of the patched layer (direction / random / unpatched).")
    print("ACTION effect is the primary measure; GAIT can move the other way when the policy acts on a belief.\n")
    view = summ.copy()
    view["interval"] = view.apply(lambda r: f"[{r.lo:+.2f}, {r.hi:+.2f}]", axis=1)
    for measure in ("action", "gait"):
        v = view[view.measure == measure].set_index(["layer", "direction"]).reindex(
            [(l, d) for l in layers for d in directions if (l, d) in set(zip(view.layer, view.direction))])
        print(f"{measure.upper()} effect")
        cols = ["effect", "interval", "specific", "random_mean", "random_absmax", "p_random", "beats_all"]
        if measure == "action" and "mahal_dir" in v.columns:
            cols += ["mahal_dir", "mahal_random", "mahal_unpatched"]
        print(v[cols].round(2).to_string())
        print()
    for kind in directions:
        reads = eff[eff.kind == kind]
        read_cols = [c for c in reads.columns if c.startswith("read/")]
        if read_cols and not reads.empty:
            r = reads.groupby(["layer", "target"])[read_cols].mean().round(2)
            print(f"probe readings during the {kind} patch (by patched layer and target):")
            print(r.to_string())
            print()
    ref = eps[eps.kind == "none"].groupby("recipient")[list(patching.GAIT_FEATURES) + ["fell"]].mean().round(3)
    print("unpatched robots at each true value (the references):")
    print(ref.to_string())
    print(f"\nwrote {out}/patch_summary.csv, patch_pooled.csv, patch_effects.csv, patch_episodes.parquet"
          + (", directions.npz" if meandiff else ""))


if __name__ == "__main__":
    main()
