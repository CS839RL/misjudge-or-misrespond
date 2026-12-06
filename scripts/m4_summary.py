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


def run_info(d: Path) -> tuple[str, str]:
    """(run name, group): runs pooled over seeds share a group — MLP by history length, RMA students apart."""
    cfg = json.loads((d / "config.json").read_text())["run_cfg"]
    kind = cfg.get("ppo_overrides", {}).get("network_factory", {}).get("policy_kind", "mlp")
    h = int(cfg.get("obs", {}).get("history_len", 1))
    group = f"RMA student (H = {h})" if kind == "rma_student" else f"H = {h}"
    return cfg.get("run_name", d.name), group


def _group_order(g: str) -> tuple:
    return (g.startswith("RMA"), -int(g.split("H = ")[1].rstrip(")")))


def per_run(d: Path) -> None:
    name, group = run_info(d)
    print(f"\n===== {name} ({group})  [{d}]")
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
    by_h: dict[str, list[Path]] = {}
    for d in dirs:
        by_h.setdefault(run_info(d)[1], []).append(d)
    for name_ in DIAGNOSES:
        for h, ds in sorted(by_h.items(), key=lambda kv: _group_order(kv[0])):
            ds = [d for d in ds if (d / name_ / "outcomes.parquet").exists()]
            if not ds:
                continue
            oc = pd.concat([pd.read_parquet(d / name_ / "outcomes.parquet") for d in ds], ignore_index=True)
            ps = diagnose.paired_saves(oc)
            print(f"\n##### {name_}, {h}, {len(ds)} run(s): Variant A vs its matched random directions over all falls")
            print("(diff = A save rate − random save rate, 95% CI over falls, p_perm one-sided; misjudgment = per-fall")
            print(" label share, misjudgment_chance = share expected if A were just another random direction)")
            print(ps.drop(columns=["n_random"]).round(3).to_string(index=False))
            mcols = [c for c in oc if c.startswith("mahal/")]
            if mcols:
                a = oc[oc.condition == "A"].groupby("layer")[mcols].median()
                n = oc[oc.condition == "none"][mcols].median()
                print("median Mahalanobis at the patched layer, A vs unpatched:",
                      {l: f"{a.loc[l, 'mahal/' + l]:.0f} vs {n['mahal/' + l]:.0f}" for l in a.index if f"mahal/{l}" in a})


# ---------------------------------------------------------------- Markdown report (--md)

LAYER_ORDER = ("input", "h0", "h1", "h2", "logits")


def _md_table(df: pd.DataFrame, index: bool = True) -> str:
    df = df.reset_index() if index else df
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.tolist()) + " |")
    return "\n".join(lines)


def _layers(idx) -> list:
    return [l for l in LAYER_ORDER if l in set(idx)] + sorted(set(idx) - set(LAYER_ORDER))


def _short(d: Path) -> tuple[str, str, int]:
    """(column label, group, seed)."""
    cfg = json.loads((d / "config.json").read_text())["run_cfg"]
    group = run_info(d)[1]
    tag = "RMA" if group.startswith("RMA") else f"H{cfg.get('obs', {}).get('history_len', 1)}"
    return f"{tag} s{cfg.get('seed', '?')}", group, int(cfg.get("seed", 0))


def _f(x: float, nd: int = 2) -> str:
    return "" if pd.isna(x) else f"{x:.{nd}f}"


def markdown(dirs: list[Path], teacher_checks: list[Path] = ()) -> str:
    dirs = sorted(dirs, key=lambda d: (_group_order(_short(d)[1]), _short(d)[2]))
    names = {d: _short(d)[0] for d in dirs}
    prop = json.loads((dirs[0] / "config.json").read_text())["run_cfg"].get("domain_randomization", {}).get("type", "")
    out = [f"# M4 summary ({prop})", "",
           f"{len(dirs)} runs: " + ", ".join(f"`{d.name}`" for d in dirs) + ".", "",
           "Generated by `scripts/m4_summary.py --md`. Sections: 1 runs and falls · 2 probes · 3 decodability · "
           "4 patching · 5 per-fall diagnosis pooled over seeds · 6 label shares.", ""]

    # 1. runs
    rows = []
    for d in dirs:
        f = d / "eval" / "summary.json"
        if not f.exists():
            continue
        ev = json.loads(f.read_text())
        r = {"run": names[d], "device": ev.get("device_kind", ""), "fall states": ev.get("fall_states"),
             "INVALID": ev.get("invalid_replays")}
        for k, v in ev["fall_rate_by_region"].items():
            r[k] = f"{v['falls']}/{v['episodes']} ({v['falls'] / max(v['episodes'], 1):.0%})"
        rows.append(r)
    if rows:
        out += ["## 1. Runs and falls", "", "Falls per region (episodes), saved fall states, and unpatched replays "
                "that did not reproduce (INVALID, must be 0).", "", _md_table(pd.DataFrame(rows), index=False), ""]

    # 2. probes
    tabs = {}
    for d in dirs:
        f = d / "probe" / "probe_summary.csv"
        if f.exists():
            pr = pd.read_csv(f)
            pr = pr[pr.region == "all_in_range"].pivot(index="layer", columns="control", values="r2")
            tabs[names[d]] = pr.apply(lambda r: f"{r['none']:.2f} ({r.get('random_init', float('nan')):.2f})", axis=1)
    if tabs:
        t = pd.DataFrame(tabs)
        t = t.loc[_layers(t.index)]
        out += ["## 2. Linear probes", "", "Held-out R² over the training range, trained network (random-init network "
                "in brackets). Similar numbers = the layer is no more readable than an untrained one.", "",
                _md_table(t.rename_axis("layer")), ""]

    # 3. decodability
    dec = []
    for d in dirs:
        for f in sorted((d / "probe").glob("decode_*.csv")):
            t = pd.read_csv(f)
            t["run"], t["H"] = names[d], _short(d)[1]
            t["range"] = f"{t.min_value.iloc[0]:g}–{t.max_value.iloc[0]:g}"
            t["range_lo"] = t.min_value.iloc[0]
            dec.append(t)
    if dec:
        dec = pd.concat(dec, ignore_index=True)
        out += ["## 3. Decodability", "",
                "Probes refitted on a value range only, held-out R² by episode. Cell = trained (random-init). "
                "`avg w` = causal moving average over w recorded samples; MLP = MLP probe; shuffled = linear probe "
                "on episode-shuffled labels (should be ≤ 0). Mean over seeds, per-run tables below.", ""]
        cols = [("linear", 1), ("linear", 5), ("linear", 15), ("mlp", 1), ("mlp", 15)]
        def cell(g, probe, w):
            tr = g[(g.source == "trained") & (g.probe == probe) & (g.window == w)].r2.mean()
            rn = g[(g.source == "random_init") & (g.probe == probe) & (g.window == w)].r2.mean()
            return f"{_f(tr)} ({_f(rn)})" if not pd.isna(tr) else ""
        def dec_table(g):
            rows = []
            for layer in _layers(g.layer.unique()):
                gl = g[g.layer == layer]
                r = {"layer": layer}
                for probe, w in cols:
                    r[f"{'MLP' if probe == 'mlp' else 'linear'} {'step' if w == 1 else f'avg {w}'}"] = cell(gl, probe, w)
                r["shuffled avg 15"] = _f(gl[(gl.probe == "linear_shuffled") & (gl.window == 15)].r2.mean())
                rows.append(r)
            return _md_table(pd.DataFrame(rows), index=False)
        ranges = dec.sort_values("range_lo")["range"].unique()
        for rng in ranges:
            for h in sorted(dec.H.unique(), key=_group_order):
                g = dec[(dec["range"] == rng) & (dec.H == h)]
                if len(g):
                    out += [f"### Value {rng}, {h} (mean of {g.run.nunique()} seeds)", "", dec_table(g), ""]
        out += ["<details><summary>Per-run decodability tables</summary>", ""]
        for rng in ranges:
            for run in dec.run.unique():
                g = dec[(dec["range"] == rng) & (dec.run == run)]
                if len(g):
                    out += [f"**{run}, value {rng}**", "", dec_table(g), ""]
        out += ["</details>", ""]

    # 4. patching
    pat = []
    for d in dirs:
        f = d / "patch" / "patch_summary.csv"
        if f.exists():
            t = pd.read_csv(f)
            t["run"] = names[d]
            pat.append(t)
    if pat:
        pat = pd.concat(pat, ignore_index=True)
        out += ["## 4. Patching (set the reading to a target value)", "",
                "Pooled effect: 1 = the patched robot's action (gait) moves all the way to that of a robot that "
                "really has the target value, 0 = no change; 95% CI in brackets. **✓** = beats all matched random "
                "directions (with 20 random directions the smallest p is 1/21 ≈ 0.05). `rnd` = mean / max |effect| of "
                "the random directions. `M` = median Mahalanobis of patched / unpatched activations.", ""]
        for measure in ("action", "gait"):
            g = pat[pat.measure == measure]
            if not len(g):
                continue
            rows = []
            for direction in g.direction.unique():
                for layer in _layers(g.layer.unique()):
                    r = {"direction": direction, "layer": layer}
                    for run in g.run.unique():
                        x = g[(g.run == run) & (g.layer == layer) & (g.direction == direction)]
                        if len(x):
                            x = x.iloc[0]
                            s = f"{x.effect:.2f} [{x.lo:.2f}, {x.hi:.2f}]{' ✓' if x.beats_all else ''}"
                            s += f"<br>rnd {x.random_mean:.2f} / {x.random_absmax:.2f}"
                            if measure == "action" and "mahal_dir" in x:
                                s += f"<br>M {x.mahal_dir:.0f} / {x.mahal_unpatched:.0f}"
                            r[run] = s
                    rows.append(r)
            title = "### Action effect" if measure == "action" else "### Gait effect"
            body = _md_table(pd.DataFrame(rows), index=False)
            out += ([title, "", body, ""] if measure == "action" else
                    ["<details><summary>Gait effect</summary>", "", body, "", "</details>", ""])

    # 5. pooled per-fall diagnosis
    by_h: dict[str, list[Path]] = {}
    for d in dirs:
        by_h.setdefault(_short(d)[1], []).append(d)
    first = True
    for name_ in DIAGNOSES:
        for h, ds in sorted(by_h.items(), key=lambda kv: _group_order(kv[0])):
            ds = [d for d in ds if (d / name_ / "outcomes.parquet").exists()]
            if not ds:
                continue
            if first:
                out += ["## 5. Per-fall diagnosis, pooled over seeds", "",
                        "Variant A (reading set to the true value, every step from the saved state) against its "
                        "matched random directions of the same size, over all falls. `diff` = A save rate − random "
                        "save rate with a 95% bootstrap CI over falls; `p` = one-sided permutation p (A exchangeable "
                        "with its controls); **bold** = p < 0.05 (expect ~5% of cells by chance). `MISJ` = per-fall "
                        "MISJUDGMENT share vs the share expected if A were just another random direction.", ""]
                first = False
            oc = pd.concat([pd.read_parquet(d / name_ / "outcomes.parquet") for d in ds], ignore_index=True)
            ps = diagnose.paired_saves(oc)
            ps["layer"] = pd.Categorical(ps.layer, _layers(ps.layer.unique()))
            regions = [r for r in ("rare", "hole", "beyond", "common") if r in set(ps.region)]
            ps["region"] = pd.Categorical(ps.region, regions + sorted(set(ps.region) - set(regions)))
            ps = ps.sort_values(["region", "delta_s", "layer"])
            rows = []
            for _, x in ps.iterrows():
                sig = x.p_perm < 0.05
                b = (lambda s: f"**{s}**") if sig else (lambda s: s)
                rows.append({"region": x.region, "Δ s": f"{x.delta_s:g}", "layer": x.layer, "falls": int(x.falls),
                             "A saves": _f(x.A_save), "random saves": _f(x.random_save),
                             "diff [95% CI]": b(f"{x['diff']:+.3f} [{x.diff_lo:+.3f}, {x.diff_hi:+.3f}]"),
                             "p": b(_f(x.p_perm, 3)), "MISJ (chance)": f"{x.misjudgment:.3f} ({x.misjudgment_chance:.3f})"})
            nsig = int((ps.p_perm < 0.05).sum())
            direction = "probe direction" if name_ == "diagnose" else "mean-difference direction"
            out += [f"### {direction}, {h} ({len(ds)} runs)", "",
                    f"{nsig} of {len(ps)} cells with p < 0.05 (≈ {0.05 * len(ps):.1f} expected by chance).", "",
                    _md_table(pd.DataFrame(rows), index=False), ""]
            mcols = [c for c in oc if c.startswith("mahal/")]
            if mcols:
                a = oc[oc.condition == "A"].groupby("layer")[mcols].median()
                n = oc[oc.condition == "none"][mcols].median()
                p99 = {l: oc[f"mahal_p99/{l}"].median() for l in a.index if f"mahal_p99/{l}" in oc}
                ms = ", ".join(f"{l} {a.loc[l, 'mahal/' + l]:.0f} vs {n['mahal/' + l]:.0f}"
                               + (f" (training p99 {p99[l]:.0f})" if l in p99 else "")
                               for l in _layers(a.index) if f"mahal/{l}" in a)
                out += [f"Median Mahalanobis at the patched layer, A vs unpatched: {ms}.", ""]

    # 5b. privileged-teacher check (scripts/teacher_check.py), if given
    if teacher_checks:
        tc = pd.concat([pd.read_parquet(f) for f in teacher_checks], ignore_index=True)
        tc["policy"] = tc["run_id"].str.replace(r"_s\d+$", "", regex=True)
        g = tc.groupby(["policy", "region", "delta_s"]).agg(
            runs=("run_id", "nunique"), falls=("teacher_fell", "size"),
            teacher_survives=("teacher_fell", lambda f: f"{1 - f.mean():.2f}"))
        regions = ["rare", "hole", "beyond", "common"]
        g = g.reset_index()
        g["region"] = pd.Categorical(g.region, [r for r in regions if r in set(g.region)])
        g = g.sort_values(["policy", "region", "delta_s"])
        out += ["## 5b. Privileged teacher from the same fall States", "",
                "The RMA teacher (acting on the true value) replaces the policy from each saved State Δ before the "
                "fall. Teacher also falls = UNRECOVERABLE at Δ for this teacher; teacher survives = knowing the "
                "value would have been enough from there. (For an RMA student this equals Variant A on `z`.)", "",
                _md_table(g.rename(columns={"delta_s": "Δ s"}), index=False), ""]

    # 6. label shares
    lab_rows = []
    for d in dirs:
        for name_ in DIAGNOSES:
            f = d / name_ / "labels.parquet"
            if f.exists():
                lab = pd.read_parquet(f)
                rb = lab[lab.region.isin(["rare", "beyond"])]
                sh = rb.groupby(["layer", "delta_s"])["label"].value_counts(normalize=True).unstack(fill_value=0)
                for (layer, ds_), r in sh.iterrows():
                    lab_rows.append({"run": names[d], "direction": "probe" if name_ == "diagnose" else "meandiff",
                                     "layer": layer, "Δ s": f"{ds_:g}", **{k: f"{v:.2f}" for k, v in r.items()}})
    if lab_rows:
        out += ["## 6. Per-fall label shares (rare + beyond)", "",
                "Descriptive only: with frequent saves the per-fall MISJUDGMENT rule fires by chance (section 5 "
                "has the test).", "", "<details><summary>Label shares per run</summary>", "",
                _md_table(pd.DataFrame(lab_rows).fillna("0.00"), index=False), "", "</details>", ""]
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+")
    p.add_argument("--write", help="also write the summary to this file")
    p.add_argument("--md", help="also write a Markdown report (tables, readable on GitHub) to this file")
    p.add_argument("--teacher_checks", nargs="*", default=[], help="teacher_check.py parquet files (Markdown report)")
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
    if args.md:
        Path(args.md).write_text(markdown(dirs, [Path(f) for f in args.teacher_checks]))
        print(f"wrote {args.md}")


if __name__ == "__main__":
    main()
