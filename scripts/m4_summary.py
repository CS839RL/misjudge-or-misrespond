"""Summary of M4 results — the output to paste back. Per result dir, then pooled over seeds per history
length (the paired test of Variant A against its matched random directions, 06 Q28 (b)).

A result dir holds config.json, eval/, probe/, patch/, diagnose/, diagnose_meandiff/ (the layout
scripts/m4_pipeline.py writes; a Colab run dir has the same layout). No GPU needed.

    python scripts/m4_summary.py out/m3_friction_h15_s0_m4 out/m3_friction_h15_s1_m4 ...
    python scripts/m4_summary.py out/*_m4 --write m4_summary.txt
"""

import argparse
import contextlib
import io
import json
from pathlib import Path

import pandas as pd

from drdiag.analysis import diagnose

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 400)
DIAGNOSES = ("diagnose", "diagnose_meandiff")


def run_info(d: Path) -> tuple[str, int]:
    cfg = json.loads((d / "config.json").read_text())["run_cfg"]
    return cfg.get("run_name", d.name), int(cfg.get("obs", {}).get("history_len", 1))


def per_run(d: Path) -> None:
    name, h = run_info(d)
    print(f"\n===== {name} (H = {h})  [{d}]")
    if (d / "eval" / "summary.json").exists():
        ev = json.loads((d / "eval" / "summary.json").read_text())
        print("falls:", {k: f"{v['falls']}/{v['episodes']}" for k, v in ev["fall_rate_by_region"].items()},
              "| fall states", ev.get("fall_states"), "INVALID", ev.get("invalid_replays"),
              "| device", ev.get("settings", {}).get("device_kind", ev.get("device_kind")))
    if (d / "probe" / "probe_summary.csv").exists():
        pr = pd.read_csv(d / "probe" / "probe_summary.csv")
        r2 = pr[pr.region == "all_in_range"].pivot(index="layer", columns="control", values="r2")
        print("probe R² in range (held-out episodes):")
        print(r2.round(3).to_string())
    for f in sorted((d / "probe").glob("decode_*.csv")):
        t = pd.read_csv(f)
        lo, hi = t.min_value.iloc[0], t.max_value.iloc[0]
        t["v"] = t.r2.round(2).astype(str) + " (" + t.spearman.round(2).astype(str) + ")"
        print(f"decodability on {lo:g} ≤ value ≤ {hi:g}: held-out R² (Spearman); columns = source / probe / window")
        print(t.pivot_table(index="layer", columns=["source", "probe", "window"], values="v", aggfunc="first").to_string())
    if (d / "patch" / "patch_summary.csv").exists():
        ps = pd.read_csv(d / "patch" / "patch_summary.csv")
        cols = [c for c in ("layer", "direction", "effect", "lo", "hi", "specific", "random_mean", "random_absmax",
                            "p_random", "beats_all", "mahal_dir", "mahal_random", "mahal_unpatched") if c in ps]
        for measure in ("action", "gait"):
            print(f"patching, pooled {measure.upper()} effect (1 = all the way to a robot that has the target value):")
            print(ps[ps.measure == measure][cols if measure == "action" else cols[:10]].round(2).to_string(index=False))
    for name_ in DIAGNOSES:
        f = d / name_ / "paired_saves.csv"
        if f.exists():
            st = json.loads((d / name_ / "settings.json").read_text()) if (d / name_ / "settings.json").exists() else {}
            print(f"{name_}: {st.get('wall_s', '?')} s; label shares at each layer, rare + beyond:")
            lab = pd.read_parquet(d / name_ / "labels.parquet")
            rb = lab[lab.region.isin(["rare", "beyond"])]
            print(rb.groupby(["layer", "delta_s"])["label"].value_counts(normalize=True).unstack(fill_value=0).round(2).to_string())


def pooled(dirs: list[Path]) -> None:
    by_h: dict[int, list[Path]] = {}
    for d in dirs:
        by_h.setdefault(run_info(d)[1], []).append(d)
    for name_ in DIAGNOSES:
        for h, ds in sorted(by_h.items(), reverse=True):
            ds = [d for d in ds if (d / name_ / "outcomes.parquet").exists()]
            if not ds:
                continue
            oc = pd.concat([pd.read_parquet(d / name_ / "outcomes.parquet") for d in ds], ignore_index=True)
            ps = diagnose.paired_saves(oc)
            print(f"\n##### {name_}, H = {h}, {len(ds)} run(s): Variant A vs its matched random directions over all falls")
            print("(diff = A save rate − random save rate, 95% CI over falls, p_perm one-sided; misjudgment = per-fall")
            print(" label share, misjudgment_chance = share expected if A were just another random direction)")
            print(ps.drop(columns=["n_random"]).round(3).to_string(index=False))
            mcols = [c for c in oc if c.startswith("mahal/")]
            if mcols:
                a = oc[oc.condition == "A"].groupby("layer")[mcols].median()
                n = oc[oc.condition == "none"][mcols].median()
                print("median Mahalanobis at the patched layer, A vs unpatched:",
                      {l: f"{a.loc[l, 'mahal/' + l]:.0f} vs {n['mahal/' + l]:.0f}" for l in a.index if f"mahal/{l}" in a})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+")
    p.add_argument("--write", help="also write the summary to this file")
    args = p.parse_args()
    dirs = [Path(d) for d in args.dirs if (Path(d) / "config.json").exists()]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for d in dirs:
            per_run(d)
        pooled(dirs)
    text = buf.getvalue()
    print(text)
    if args.write:
        Path(args.write).write_text(text)


if __name__ == "__main__":
    main()
