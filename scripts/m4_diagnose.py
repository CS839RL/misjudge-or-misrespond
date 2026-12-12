"""Per-fall diagnosis of a trained run (docs/03 §6): replay every saved fall unpatched, with the
estimate set to the true value (Variant A) at each layer, with matched random directions, and
(beyond range) clamped to the training range.

Needs, for the run:
    python scripts/m3_eval.py   --run_dir RUN --out_dir RUN/eval      # fall States (same GPU model!)
    python scripts/probe_run.py --run_dir RUN                          # RUN/probe/probes.npz
Then:
    python scripts/m4_diagnose.py --run_dir RUN
    python scripts/m4_diagnose.py --run_dir RUN --eval_dir RUN/eval_hole --out_dir RUN/diagnose_hole

Writes to <run_dir>/diagnose/ (or --out_dir):
    outcomes.parquet   one row per (fall, Δ, condition, layer, random direction)
    labels.parquet     one row per (fall, Δ, layer): provisional label (diagnose.label)
    label_shares.csv   label shares per (layer, region, Δ)
    paired_saves.csv   A vs matched random directions over all falls per (layer, region, Δ) (06 Q28)
Exit code 1 if any unpatched replay fails to reproduce its fall (INVALID).
"""

from drdiag import xla_flags

xla_flags.set_replay_flags()  # before jax touches a device: same flags as fall collection (06 Q27)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from drdiag.analysis import diagnose, patching, probes  # noqa: E402
from drdiag.analysis import record as record_mod  # noqa: E402  (`record` below is the run record)
from drdiag.train import stock  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--eval_dir", help="default: <run_dir>/eval")
    p.add_argument("--probe_dir", help="default: <run_dir>/probe")
    p.add_argument("--out_dir", help="default: <run_dir>/diagnose")
    p.add_argument("--layers", default="input,h0,h1,h2")
    p.add_argument("--n_random", type=int, default=5)
    p.add_argument("--extra_s", type=float, default=2.0, help="replay this long past the recorded fall")
    p.add_argument("--deltas_s", help="comma-separated subset of the collected Δ (default: all)")
    p.add_argument("--regions", default="rare,hole,beyond,common")
    p.add_argument("--max_random_saves", type=int, default=1, help="Q13: A is a save only if ≤ this many random directions save")
    p.add_argument("--no_ood", action="store_true", help="skip the Mahalanobis distance")
    p.add_argument("--direction", choices=["probe", "meandiff"], default="probe",
                   help="patch direction: probe (Variant A, w/‖w‖) or meandiff (β from <probe_dir>/activations.npz)")
    p.add_argument("--allow_other_device", action="store_true", help="CPU tests only: replay on another device kind")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    eval_dir = Path(args.eval_dir or run_dir / "eval")
    probe_dir = Path(args.probe_dir or run_dir / "probe")
    out = Path(args.out_dir or run_dir / "diagnose")
    out.mkdir(parents=True, exist_ok=True)
    env, networks, params, record = stock.load_networks(run_dir)
    probes_by_layer = probes.load_probes(probe_dir / "probes.npz")
    est = getattr(networks.policy_network, "estimate_layer", None)
    if est is not None:
        # An explicit estimate (RMA student "z", raw units): Variant A sets it to the true value exactly
        # (w = 1, b = 0) — RMA's ẑ → z swap, which is also the privileged-teacher check.
        probes_by_layer[est] = probes.Probe(w=np.ones(1), b=0.0, alpha=0.0)
    settings = diagnose.Settings(
        layers=tuple(args.layers.split(",")), n_random=args.n_random, extra_s=args.extra_s,
        deltas_s=tuple(float(d) for d in args.deltas_s.split(",")) if args.deltas_s else None,
        regions=tuple(args.regions.split(",")), direction=args.direction,
    )
    meandiff = None
    if args.direction == "meandiff":
        ds = record_mod.ActivationDataset.load(probe_dir / "activations.npz")
        keep = ds.meta["region"].to_numpy() != "beyond"
        meandiff = {l: patching.mean_difference_direction(ds.acts[l][keep], ds.meta["value"].to_numpy()[keep])
                    for l in settings.layers}
    ood = None
    if not args.no_ood:
        acts = probe_dir / "activations.npz"
        if acts.exists():
            ood = diagnose.OODScorer.from_dataset(acts, settings.layers)
        else:
            print(f"no {acts}: skipping the OOD distance (re-run probe_run.py without --no_save_acts)")

    t0 = time.monotonic()
    outcomes = diagnose.diagnose(env, networks, params, record, eval_dir, probes_by_layer, settings, ood,
                                 allow_other_device=args.allow_other_device, meandiff=meandiff)
    outcomes.to_parquet(out / "outcomes.parquet", index=False)
    labels = pd.concat([diagnose.label(outcomes, l, args.max_random_saves) for l in settings.layers], ignore_index=True)
    labels.to_parquet(out / "labels.parquet", index=False)
    shares = diagnose.label_shares(labels)
    shares.to_csv(out / "label_shares.csv", index=False)
    paired = diagnose.paired_saves(outcomes, args.max_random_saves)
    paired.to_csv(out / "paired_saves.csv", index=False)
    (out / "settings.json").write_text(json.dumps({**vars(args), "wall_s": round(time.monotonic() - t0, 1)}, indent=2))

    invalid = int((labels[labels.layer == settings.layers[0]]["label"] == "INVALID").sum())
    falls = labels[labels.layer == settings.layers[0]]
    print(f"\n{len(falls)} (fall, Δ) diagnosed in {time.monotonic() - t0:.0f} s; INVALID: {invalid}")
    print("\nlabel shares per layer / region / Δ:")
    print(shares.to_string(index=False))
    survive = outcomes[outcomes.condition != "none"].groupby(["layer", "condition", "region"])["fell"].apply(lambda f: 1 - f.mean())
    print("\nsurvival rate per layer / condition / region:")
    print(survive.unstack("region").round(3).to_string())
    print("\nA vs its random directions over all falls (06 Q28 (b)): paired difference, 95% CI, permutation p;")
    print("per-fall MISJUDGMENT share vs the share expected by chance:")
    print(paired.round(3).to_string(index=False))
    print(f"\nwrote {out}/outcomes.parquet, labels.parquet, label_shares.csv, paired_saves.csv")
    if invalid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
