"""Variant B and the whole-layer patch (docs/03 §6 steps 4, 6; 06 Q36) on a run that already has its
per-fall diagnosis (m4_diagnose.py) and, optionally, its teacher check (m4_teacher.py). Replays the
same fall States, so it must run on the device kind the falls were collected on (as m4_diagnose).

    python scripts/m4_donor.py --run_dir runs/payload_h15_s1

Layers and patch direction default to what m4_diagnose used (<out_dir>/settings.json).
Writes to <run_dir>/diagnose/ (or --out_dir):
    outcomes_bw.parquet        one row per (fall, Δ, condition ∈ {none, B_lower, B_upper, whole}, layer)
    labels_full.parquet        diagnose.label with A, clamp, B, whole and (if teacher.parquet) the teacher
    label_shares_full.csv
Exit code 1 if any unpatched replay fails to reproduce its fall (INVALID).
"""

from drdiag import xla_flags

xla_flags.set_replay_flags()  # before jax touches a device: same flags as fall collection (06 Q27)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from drdiag.analysis import diagnose, patching, probes  # noqa: E402
from drdiag.analysis import record as record_mod  # noqa: E402
from drdiag.train import stock  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--eval_dir", help="default: <run_dir>/eval")
    p.add_argument("--probe_dir", help="default: <run_dir>/probe")
    p.add_argument("--out_dir", help="default: <run_dir>/diagnose (where outcomes.parquet is)")
    p.add_argument("--layers", help="default: the layers m4_diagnose used")
    p.add_argument("--direction", choices=["probe", "meandiff"], help="default: what m4_diagnose used")
    p.add_argument("--conditions", default="B,whole")
    p.add_argument("--extra_s", type=float, default=2.0)
    p.add_argument("--deltas_s", help="comma-separated subset of the collected Δ (default: all)")
    p.add_argument("--regions", default="rare,hole,beyond,common")
    p.add_argument("--max_random_saves", type=int, default=1)
    p.add_argument("--allow_other_device", action="store_true", help="CPU tests only")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    eval_dir = Path(args.eval_dir or run_dir / "eval")
    probe_dir = Path(args.probe_dir or run_dir / "probe")
    out = Path(args.out_dir or run_dir / "diagnose")
    prev = json.loads((out / "settings.json").read_text()) if (out / "settings.json").exists() else {}
    layers = tuple((args.layers or prev.get("layers") or "h0").split(","))
    direction = args.direction or prev.get("direction") or "probe"
    if prev and (prev.get("extra_s", 2.0) != args.extra_s):
        print(f"note: m4_diagnose used extra_s={prev.get('extra_s')}, this run {args.extra_s}")
    print(f"layers {layers}, direction {direction}, conditions {args.conditions}")

    env, networks, params, record = stock.load_networks(run_dir)
    probes_by_layer = probes.load_probes(probe_dir / "probes.npz")
    settings = diagnose.Settings(
        layers=layers, extra_s=args.extra_s, direction=direction, conditions=tuple(args.conditions.split(",")),
        deltas_s=tuple(float(d) for d in args.deltas_s.split(",")) if args.deltas_s else None,
        regions=tuple(args.regions.split(",")),
    )
    acts_path = probe_dir / "activations.npz"
    value_means = diagnose.ValueMeans.from_dataset(acts_path, layers)
    meandiff = None
    if direction == "meandiff":
        ds = record_mod.ActivationDataset.load(acts_path)
        keep = ds.meta["region"].to_numpy() != "beyond"
        meandiff = {l: patching.mean_difference_direction(ds.acts[l][keep], ds.meta["value"].to_numpy()[keep])
                    for l in layers}

    t0 = time.monotonic()
    extra = diagnose.diagnose(env, networks, params, record, eval_dir, probes_by_layer, settings,
                              allow_other_device=args.allow_other_device, meandiff=meandiff, value_means=value_means)
    extra.to_parquet(out / "outcomes_bw.parquet", index=False)
    none = extra[extra.condition == "none"]
    invalid = int((~none["reproduced"]).sum())
    print(f"\n{len(none)} (fall, Δ) replayed in {time.monotonic() - t0:.0f} s; INVALID: {invalid}")
    surv = extra[extra.condition != "none"].groupby(["layer", "condition", "region"])["fell"].apply(lambda f: 1 - f.mean())
    print("\nsurvival rate per layer / condition / region:")
    print(surv.unstack("region").round(3).to_string())

    if (out / "outcomes.parquet").exists():
        outcomes = pd.read_parquet(out / "outcomes.parquet")
        teacher = pd.read_parquet(out / "teacher.parquet") if (out / "teacher.parquet").exists() else None
        if teacher is None:
            print("\nno teacher.parquet: unsaved falls are labelled A_B_WHOLE_FAIL (run m4_teacher.py)")
        labels = pd.concat([diagnose.label(outcomes, l, args.max_random_saves, teacher=teacher, extra=extra)
                            for l in layers], ignore_index=True)
        labels.to_parquet(out / "labels_full.parquet", index=False)
        shares = diagnose.label_shares(labels)
        shares.to_csv(out / "label_shares_full.csv", index=False)
        print("\nlabel shares per layer / region / Δ (A, clamp, B, whole, teacher):")
        print(shares.to_string(index=False))
        print(f"\nwrote {out}/outcomes_bw.parquet, labels_full.parquet, label_shares_full.csv")
    else:
        print(f"\nno {out}/outcomes.parquet (run m4_diagnose.py first for labels); wrote outcomes_bw.parquet")
    (out / "settings_bw.json").write_text(json.dumps({**vars(args), "layers": ",".join(layers), "direction": direction,
                                                      "wall_s": round(time.monotonic() - t0, 1)}, indent=2))
    if invalid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
