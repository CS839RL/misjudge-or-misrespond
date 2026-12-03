"""Is the property decodable at all where it matters (06 Q28 (a))?

Refits probes on a subset of the probing rows only (default: in-range and hole rows with value ≤
0.45 — for friction, where the gait still changes with μ), with linear and MLP probes, on single
samples and on causal moving averages over the last N recorded samples of the episode, for the
trained network and a random-init one of the same architecture on the same observations.

Needs RUN/probe/activations.npz (scripts/probe_run.py without --no_save_acts). No simulation.

    python scripts/decode_check.py --run_dir RUN
    python scripts/decode_check.py --run_dir RUN --min_value 0.45 --max_value 0.8   # the flat range, for contrast

Writes <probe_dir>/decode_<min>_<max>.csv.
"""

import argparse
import time
from pathlib import Path

import pandas as pd

from drdiag.analysis import probes, record
from drdiag.train import stock


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--probe_dir", help="default: <run_dir>/probe")
    p.add_argument("--min_value", type=float, default=0.0)
    p.add_argument("--max_value", type=float, default=0.45)
    p.add_argument("--layers", default="input,h0,h1,h2,logits")
    p.add_argument("--windows", default="1,5,15", help="moving-average lengths in recorded samples (probe_run stride)")
    p.add_argument("--mlp_windows", default="1,15", help="windows that also get an MLP probe ('' for none)")
    p.add_argument("--mlp_epochs", type=int, default=40)
    p.add_argument("--no_random_init", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    probe_dir = Path(args.probe_dir or Path(args.run_dir) / "probe")
    ds = record.ActivationDataset.load(probe_dir / "activations.npz")
    layers = [l for l in args.layers.split(",") if l in ds.acts]
    rows = ((ds.meta["region"] != "beyond") & ds.meta["value"].between(args.min_value, args.max_value)).to_numpy()
    stride_s = float(ds.info.get("stride", 10)) / 50.0 if "stride" in ds.info else None
    print(f"{rows.sum()} rows, {ds.meta.episode[rows].nunique()} episodes, values "
          f"{sorted(ds.meta.value[rows].unique().round(3))}" + (f"; one sample = {stride_s:.2f} s" if stride_s else ""))

    ctrl = None
    if not args.no_random_init:
        _, networks, params, _ = stock.load_networks(args.run_dir)
        ctrl = record.control_activations(networks, params, ds.obs, seed=args.seed + 1)
    t0 = time.monotonic()
    table = probes.decodability(
        ds.acts, ds.meta, ctrl, layers, rows,
        windows=[int(w) for w in args.windows.split(",")],
        mlp_windows=[int(w) for w in args.mlp_windows.split(",") if w],
        mlp_cfg=probes.MLPProbeConfig(epochs=args.mlp_epochs, seed=args.seed), seed=args.seed,
    )
    table.insert(0, "run_dir", str(args.run_dir))
    table["min_value"], table["max_value"] = args.min_value, args.max_value
    out = probe_dir / f"decode_{args.min_value:g}_{args.max_value:g}.csv"
    table.to_csv(out, index=False)

    pd.set_option("display.width", 200)
    for metric in ("r2", "spearman"):
        piv = table.pivot_table(index=["layer"], columns=["source", "probe", "window"], values=metric)
        piv = piv.reindex(layers)
        print(f"\n{metric} on held-out episodes, {args.min_value:g} ≤ value ≤ {args.max_value:g} "
              "(columns: source / probe / window in samples):")
        print(piv.round(3).to_string())
    print(f"\n({time.monotonic() - t0:.0f} s) wrote {out}")


if __name__ == "__main__":
    main()
