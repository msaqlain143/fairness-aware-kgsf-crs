#!/usr/bin/env python
"""23.19: the trade-off figure of 23.14 with a readable F axis. Presentation only.

Follows docs/AMENDMENT_3_RANK_MATCHED_PLACEBO.md, Section 17.4. Reads the saved 23.14 CSV files; no value,
curve or selected point changes. Colours, markers, panels and the retention range are those of 23.14.

Run: .venv/Scripts/python.exe 23_19_redraw_fig_tradeoff.py
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import pandas as pd

from revised_faircrs import experiment as X
from revised_faircrs import movielens_2313 as M
from revised_faircrs import rankmatched_2317 as R
from revised_faircrs import tradeoff_2311 as T

E14 = importlib.import_module("23_14_tradeoff_movielens")
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_19_fig_tradeoff"
PANELS = (("KGSF", "all", "(a) KGSF"), ("KBRD", "all", "(b) KBRD"), ("KBRD", M.NEAR, "(c) KBRD without near-flat turns"))
XLIM, YLIM, MARGIN = (0.93, 1.012), (0.9, 3.6), 0.06


def draw(P, Q, path):
    """Same content as 23.14 `plot`; linear axis and the margin as a scale bar."""
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.size": 7.5, "axes.linewidth": 0.6})
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(3, 1, figsize=(3.4, 7.6), sharex=True, sharey=True)
    for ax, (b, sub, title) in zip(axes, PANELS):
        p0, q0 = P[(P.backbone == b) & (P.turns == sub)], Q[(Q.backbone == b) & (Q.turns == sub)]
        for s, (col, ls, mk) in T.STYLE.items():
            p, q = p0[p0.system == s], q0[q0.system == s]
            c = T.pareto(p["Recall@10_retention"], p.F_n5, p.coverage_ok)
            ax.plot(c[:, 0], c[:, 1], ls=ls, color=col, lw=1.2, zorder=2)
            for x, y, r in zip(q["Recall@10_retention"], q.F_n5, q.r):
                main = r == M.R_PRIMARY
                ax.plot(x, y, mk, color=col, mfc=col if main and ls == "-" else "white", ms=5.5 if main else 3.2, mew=0.9, zorder=4 if main else 3)
        ax.plot(1, p0[p0.system == M.BB].F_n5.iloc[0], "*", color="black", ms=7, zorder=5)
        ax.errorbar(1.0085, 1.13, yerr=MARGIN / 2, color="0.25", lw=1, capsize=2, capthick=0.8)
        ax.text(1.0065, 1.13, f"margin {MARGIN:.2f}", ha="right", va="center", fontsize=6.3, color="0.25")
        ax.set_xlim(*XLIM); ax.set_ylim(*YLIM); ax.set_yticks([1, 1.5, 2, 2.5, 3, 3.5]); ax.set_ylabel("$F$ (lower is fairer)")
        ax.set_title(title, fontsize=8, loc="left"); ax.grid(color="0.92", lw=0.5); ax.set_axisbelow(True)
        ax.tick_params(labelbottom=True)
        for e in ("top", "right"):
            ax.spines[e].set_visible(False)
    axes[-1].set_xlabel("Realised Recall@10 retention")
    h = [Line2D([], [], color=c, ls=l, marker=m, ms=4.5, mfc=c if l == "-" else "white", lw=1.2, label=s) for s, (c, l, m) in T.STYLE.items()]
    h += [Line2D([], [], color="black", marker="*", ls="", ms=6, label=M.BB)]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=6.8)
    fig.tight_layout(rect=(0, 0.70 / 7.6, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--preview", type=Path, help="write only a PNG to this path, for checking the layout")
    a = ap.parse_args()
    src = {f: E14.OUT / f"{f}.csv" for f in ("all_settings", "main_table")}
    P, Q = (pd.read_csv(f) for f in src.values())
    P, Q = P[P.analysis == "main"], Q[Q.system.isin(T.STYLE)]
    if a.preview:
        return draw(P, Q, a.preview)
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    info = R.amendment_info()
    a.out.mkdir(parents=True)
    draw(P, Q, a.out / "fig_tradeoff.pdf")
    vis = P["Recall@10_retention"].between(*XLIM)
    note = {"settings": len(P), "settings_left_of_retention_range_not_shown": int((P["Recall@10_retention"] < XLIM[0]).sum()), "settings_right_of_range_not_shown": int((P["Recall@10_retention"] > XLIM[1]).sum()),
            "settings_in_retention_range_outside_F_axis": int((~P[vis].F_n5.between(*YLIM)).sum()), "selected_points": len(Q),
            "selected_points_outside_axes": int((~(Q["Recall@10_retention"].between(*XLIM) & Q.F_n5.between(*YLIM))).sum()), "settings_with_reduced_coverage": int((~P.coverage_ok).sum())}
    X.write_manifest(a.out, "23.19_redraw_fig_tradeoff", Path(__file__), {"amendment": info, "source_sha256": {f.name: X.sha256(f) for f in src.values()}, "original_figure_sha256": X.sha256(E14.OUT / "fig_tradeoff.pdf"),
                     "changes": "linear F axis, shared by the panels; margin as a scale bar; no legend entry for reduced coverage because no setting has it", "axes": {"retention": XLIM, "F": YLIM}, "counts": note, "heldout_loaded": False, "test_loaded": False})
    print(note)


if __name__ == "__main__":
    main()
