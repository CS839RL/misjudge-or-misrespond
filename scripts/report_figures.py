"""Figures for the final report (report/figures/). Reads the CHTC result tables in chtc_results/ (no simulation).

    uv run python scripts/report_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path("chtc_results")
OUT = Path("report/figures")
BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#222222", "#6b6b6b"
PROPS = [("friction", r"friction $\mu$", "rma_friction"), ("motor", "motor strength $k$", "rma_motor"),
         ("payload", "payload (kg)", "rma_payload")]
TRAIN = {"friction": (0.14, 0.8), "motor": (0.45, 1.1), "payload": (0.0, 15.0)}
XLIM = {"friction": (0.03, 0.30), "motor": (0.28, 0.62), "payload": (11.5, 20.5)}

plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 1.6,
                     "legend.frameon": False, "pdf.fonttype": 42})


def rate(df, by="value"):
    # mean over seeds of the per-seed fall rate
    return df.groupby(["seed", by]).fell.mean().groupby(by).mean()


def shade_train(ax, prop):
    lo, hi = TRAIN[prop]
    ax.axvspan(lo, hi, color="#f2f2f2", zorder=0, lw=0)


def load_eval(path_fmt):
    return pd.concat([pd.read_parquet(path_fmt.format(s=s)).assign(seed=s) for s in range(3)])


def fig_teacher_student():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1))
    for ax, (prop, label, stem) in zip(axes, PROPS):
        st = load_eval(f"{R}/{stem}_s{{s}}/student_m4/eval/episodes.parquet")
        te = load_eval(f"{R}/{stem}_teacher_s{{s}}_eval/episodes.parquet")
        shade_train(ax, prop)
        for df, name, c, m, ls in ((st, "own estimate (student)", BLUE, "o", "-"),
                                   (te, "true value (teacher)", ORANGE, "s", "--")):
            r = rate(df)
            ax.plot(r.index, 100 * r.values, color=c, marker=m, ms=3.5, ls=ls, label=name)
        ax.set_xlim(*XLIM[prop]); ax.set_xlabel(label); ax.set_ylim(bottom=-2)
    axes[0].set_ylabel("fall rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "teacher_student.pdf")


def fig_supervisor():
    df = pd.concat([pd.read_parquet(f).assign(seed=f.parent.name[-1])
                    for f in sorted((R / "supervisor").glob("*/episodes.parquet"))])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.9))
    for ax, (prop, label, stem) in zip(axes, PROPS[:2]):
        d = df[df.property == prop]
        shade_train(ax, prop)
        for mode, name, c, m, ls in (("fast", "always 1.0 m/s", BLUE, "o", "-"),
                                     ("supervised", "supervisor", ORANGE, "D", "-"),
                                     ("slow", "always 0.5 m/s", AQUA, "s", "--")):
            r = rate(d[d["mode"] == mode])
            ax.plot(r.index, 100 * r.values, color=c, marker=m, ms=3.5, ls=ls, label=name)
        ax.set_xlim(*XLIM[prop]); ax.set_xlabel(label); ax.set_ylim(bottom=-2)
    axes[0].set_ylabel("fall rate (%)")
    axes[1].legend(loc="upper right", fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "supervisor.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_teacher_student()
    fig_supervisor()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
