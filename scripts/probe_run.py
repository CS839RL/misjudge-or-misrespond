"""Probe a trained run for its randomized property, layer by layer (docs/03 §4, H1).

    python scripts/probe_run.py --run_dir runs/payload_h1_s0
    python scripts/probe_run.py --run_dir runs/payload_h1_s0 --values 0,3,6,9,10,11,12,13,15,18,20

1. Rolls the policy out at fixed property values (default: a grid over the training range plus the
   hole and rare-band centres and values beyond the range), random commands as in training, and
   records the observation and every layer's activation every `--stride` steps while the robot is up.
2. Computes the same layers for a randomly initialized network on the same observations (control).
3. Fits a ridge probe per layer, split by episode, with shuffled-label and random-init controls.

Writes to <run_dir>/probe/ (or --out_dir):
    activations.npz     the dataset (drdiag.analysis.record.ActivationDataset); skip with --no_save_acts
    probe_summary.csv   one row per (layer, control, region): r2, mae, bias, rows, episodes, alpha
    probes.npz          the real probes in raw activation units (for patching)
    probe_preds.parquet per-row predictions of the real probes
Use --reuse to probe a saved activations.npz without re-running the simulation.

Nonlinear side experiment (a small MLP probe per layer, same splits and controls; ~10-20 min on CPU):
    python scripts/probe_run.py --run_dir runs/payload_h1_s0 --reuse --probe mlp
writes probe_summary_mlp.csv and probe_preds_mlp.parquet instead.
"""

import argparse
import json
import time
from pathlib import Path

import jax
import pandas as pd

from drdiag.analysis import probes, record
from drdiag.train import stock


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--out_dir", help="default: <run_dir>/probe")
    p.add_argument("--values", help="comma-separated property values (default: grid from the run's sampler)")
    p.add_argument("--envs_per_value", type=int, default=32)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--stride", type=int, default=10, help="record every N control steps (50 Hz)")
    p.add_argument("--settle", type=float, default=1.0, help="skip the first N seconds of each episode")
    p.add_argument("--commands", choices=["random", "fixed"], default="random")
    p.add_argument("--layers", help="comma-separated layers (default: all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reuse", action="store_true", help="probe an existing activations.npz")
    p.add_argument("--no_save_acts", action="store_true")
    p.add_argument("--probe", choices=["linear", "mlp"], default="linear")
    p.add_argument("--controls", default="shuffled,random_init", help="comma-separated; '' for none")
    args = p.parse_args()

    out = Path(args.out_dir or Path(args.run_dir) / "probe")
    out.mkdir(parents=True, exist_ok=True)
    env, networks, params, run_record = stock.load_networks(args.run_dir)
    run_cfg = run_record["run_cfg"]
    layers = args.layers.split(",") if args.layers else None

    t0 = time.monotonic()
    if args.reuse:
        ds = record.ActivationDataset.load(out / "activations.npz")
    else:
        prop = record.property_eval(run_cfg, env)
        values = [float(v) for v in args.values.split(",")] if args.values else record.default_values(prop.sampler)
        print(f"{prop.name}: recording at {values}")
        ds = record.record_activations(
            networks, params, run_cfg, env, values,
            envs_per_value=args.envs_per_value, seconds=args.seconds, stride=args.stride,
            settle_s=args.settle, commands=args.commands, layers=layers, seed=args.seed,
        )
        if not args.no_save_acts:
            path = ds.save(out / "activations.npz")
            print(f"wrote {path} ({path.stat().st_size / 1e6:.0f} MB)")
    print(f"{len(ds.meta)} rows from {ds.meta.episode.nunique()} episodes ({time.monotonic() - t0:.0f} s)")

    ctrl = record.control_activations(networks, params, ds.obs, seed=args.seed + 1)
    controls = tuple(c for c in args.controls.split(",") if c)
    t1 = time.monotonic()
    table, fitted, preds = probes.probe_layers(
        ds.acts, ds.meta, control_acts=ctrl, layers=layers, seed=args.seed, kind=args.probe, controls=controls
    )
    print(f"{args.probe} probes fitted ({time.monotonic() - t1:.0f} s)")
    suffix = "" if args.probe == "linear" else f"_{args.probe}"
    table.insert(0, "run_name", run_cfg.get("run_name"))
    table["property"] = ds.info["property"]
    table["device"] = str(jax.devices()[0])
    table.to_csv(out / f"probe_summary{suffix}.csv", index=False)
    if fitted:
        probes.save_probes(out / "probes.npz", fitted)
    preds.to_parquet(out / f"probe_preds{suffix}.parquet")
    (out / "probe_info.json").write_text(json.dumps(ds.info, indent=2))

    unit = ds.info.get("unit") or ""
    r2 = table[table.region == "all_in_range"].pivot(index="layer", columns="control", values="r2")
    r2 = r2.reindex([l for l in ds.layers if l in r2.index])
    print(f"\n{args.probe} probe R² on held-out episodes (in-range values):")
    print(r2.round(3).to_string())
    mae = table[table.control == "none"].pivot(index="layer", columns="region", values="mae")
    mae = mae.reindex(r2.index)[[c for c in ("common", "rare", "hole", "beyond") if c in mae.columns]]
    print(f"\nReal probe, mean absolute error per region ({unit}):")
    print(mae.round(3).to_string())
    print(f"\nwrote {out}/probe_summary{suffix}.csv, probe_preds{suffix}.parquet" + (", probes.npz" if fitted else ""))


if __name__ == "__main__":
    main()
