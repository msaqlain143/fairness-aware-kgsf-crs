#!/usr/bin/env python
"""Experiment 23.14: trade-off curves of 23.11 with MovieLens genre labels (development run).

This is NOT the final-test script to which the original brief gave this number (now 23_16_F6_kbrd_test.py).
Follows docs/AMENDMENT_2_NEW_LABELS.md (Section 16), comparisons 6-11. Reads the lists of the four
controller arms from 23.13. Warm + tune validation only. No held-out or test data are loaded.

Run:       .venv/Scripts/python.exe 23_14_tradeoff_movielens.py
Smoke:     add --smoke --out <scratch> --run13 <23.13 smoke output> --lists <its lists>   (no effects printed)
Reproduce: add --reproduce-old with the same three folders of a 23.13 --reproduce-old run; must equal 23.11
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from revised_faircrs import ablation_2310 as A
from revised_faircrs import experiment as X
from revised_faircrs import kbrd_2309 as KB
from revised_faircrs import movielens_2313 as M
from revised_faircrs import tradeoff_2311 as T

E10 = importlib.import_module("23_10_kg_ablation_matched_utility")   # Tee, tex (unchanged)
E13 = importlib.import_module("23_13_kg_ablation_movielens")         # amendment_info
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_14_tradeoff_ml"
SAVED = ROOT / "results_revised_23" / "experiment_23_11_tradeoff"
SEED_BOOT = 23110
ALL, CURVE_GRID = "all", np.round(np.arange(0.95, 1.0001, 0.01), 2)
OTHERS, CTRL = (T.GF, T.XC, T.XP), (M.RS, M.CF)
SYSTEMS = (*M.ARMS, *OTHERS)
MAIN = f"{M.RS} - {M.CF}"


class Tradeoff(M.Study):
    def load_arms(self, folder, sha):
        """Lists and vectors of the four controller arms and the backbone, as saved by 23.13."""
        for sub in self.sets:
            for s in (*M.ARMS, M.BB):
                f = folder / f"{self.b}_{sub}_{s.replace(' ', '_')}.npz"
                if X.sha256(f) != sha[f.name]:
                    raise ValueError(f"{f.name} differs from the 23.13 manifest")
                with np.load(f) as z:
                    if not np.array_equal(z["sids"], [t.sid for t in self.turns(sub)]) or not np.array_equal(z["grid"], np.array(M.grid(s, self.cfg))):
                        raise ValueError(f"{f.name}: other turns or another grid")
                    self.V["main", sub, s, 0], self.L["main", sub, s, 0] = z["V"], [z[f"L{j}"] for j in range(A.N_FOLDS)]

    def run(self):
        self.out = {k: [] for k in ("tables", "by_fold", "main", "theta", "baseline", "lofo", "labelled", "replace", "variants", "variant_tables", "rescored", "lists")}
        for sub in self.sets:
            for r in M.R_ALL:
                self.main_analysis(sub, r)
                for v in self.structs:
                    if v != "main":
                        self.variant_analysis(v, sub, r)

    def contrast(self, gb, head, fb, x, y, label=True):
        q = {**head, "contrast": f"{x} - {y}", "x": x, "y": y, "fallback_folds_x": fb[x], "fallback_folds_y": fb[y], **gb.group_contrast(x, y)}
        return M.add_labels(q, self.lab.margin) if label else q

    def main_analysis(self, sub, r):
        turns, head = self.turns(sub), {"backbone": self.b, "turns": sub, "r": r}
        rows, fb = self.select_all("main", sub, r, SYSTEMS)
        lists, reps = self.as_lists(rows), self.cfg["reps"]
        gb = M.Boot(turns, lists, [self.S, self.S3], reps, SEED_BOOT)
        pooled, folds, _ = self.tables(head, turns, rows, fb, gb)
        self.out["tables"].append(pooled); self.out["by_fold"].append(folds)
        self.out["main"].append(self.contrast(gb, head, fb, M.RS, M.CF))
        for x, y in ((M.RS, M.CF), (M.RS, M.BB), (M.CF, M.BB)):
            self.out["theta"] += [{**head, "contrast": f"{x} - {y}", **t} for t in gb.theta_contrast(x, y)]
        base = [(c, y) for c in CTRL for y in (M.BB, *OTHERS)]
        self.out["baseline"] += [self.contrast(gb, head, fb, x, y) for x, y in base]
        if self.lab.name == "new":
            for g in [f"without {g}" for g in self.S.categories] + ["without set A", "without set B"]:
                self.out["rescored"] += [M.add_labels({**head, "analysis": g, "how": "rescored", "contrast": f"{x} - {y}", "x": x, "y": y, **gb.rescored(x, y, M.dropped(g))}, self.lab.margin)
                                         for x, y in base]
        fold = np.array([self.fold_of[t.conv] for t in turns])
        for j in range(A.N_FOLDS):
            ix = np.flatnonzero(fold != j)
            g = M.Boot([turns[i] for i in ix], {k: [lists[k][i] for i in ix] for k in CTRL}, [self.S, self.S3], reps, SEED_BOOT)
            self.out["lofo"].append({"left_out_fold": j, **self.contrast(g, head, fb, M.RS, M.CF)})
        # lists after labelled-for-labelled swaps only (16.6): constructed for analysis, never produced by a method
        lab = self.labelled["main"]
        step1 = {M.BB: rows[M.BB], **{c: np.stack([T.swap_steps(b, f, lab)[0] for b, f in zip(rows[M.BB], rows[c])]) for c in CTRL}}
        g1 = M.Boot(turns, self.as_lists(step1), [self.S, self.S3], reps, SEED_BOOT)
        for x, y in ((M.RS, M.CF), (M.RS, M.BB), (M.CF, M.BB)):
            q = self.contrast(g1, head, fb, x, y)
            if y == M.BB:
                q["shifts_exposure_between_groups"] = bool(q["d_F_n5_hi"] < 0)
            self.out["labelled"].append(q)
        self.out["replace"] += [{**head, "system": s, "fallback_folds": fb[s], **T.replacement(rows[M.BB], rows[s], self.S)} for s in SYSTEMS]
        self.out["lists"].append((f"{self.b}_{sub}_r{r}", rows))

    def variant_analysis(self, var, sub, r):
        S = self.structs[var][0]
        head = {"backbone": self.b, "turns": sub, "r": r, "analysis": var, "how": "re-selected"}
        turns = self.turns(sub)
        rows, fb = self.select_all(var, sub, r, CTRL)
        gb = M.Boot(turns, self.as_lists(rows), [S], self.cfg["reps"], SEED_BOOT)
        for x, y in ((M.RS, M.CF), (M.RS, M.BB), (M.CF, M.BB)):
            q = self.contrast(gb, head, fb, x, y, label=var != "imdb")                       # IMDb: effects and intervals only (16.3)
            self.out["variants"].append({**q, "categories": len(S.categories), "cells": S.n_cells})


def add_backbone(st):
    """Backbone vectors under every variant structure; the lists are those of the main analysis."""
    for v, (S, S3) in st.structs.items():
        if v == "main":
            continue
        for sub in st.sets:
            L = st.L["main", sub, M.BB, 0]
            V = np.zeros((1, A.N_FOLDS, S.n_cells + S3.n_cells + 4))
            for j, f in enumerate(st.sets[sub]):
                R = L[j][0]
                e = np.einsum("k,tkc->c", A.W, S.B[R])
                V[0, j] = np.concatenate([e, e, st.V["main", sub, M.BB, 0][0, j, -4:]])
            st.V[v, sub, M.BB, 0], st.L[v, sub, M.BB, 0] = V, L


def curves(P):
    """F at equal realised Recall@10 retention, interpolated along each pooled curve (descriptive)."""
    out = []
    for (b, sub, s), g in P[(P.analysis == "main") & (P.system != M.BB)].groupby(["backbone", "turns", "system"], sort=False):
        y = A.interpolate_curve(g["Recall@10_retention"], g.F_n5, g.coverage_ok, CURVE_GRID)
        out += [{"backbone": b, "turns": sub, "system": s, "recall_retention": x, "F_n5": v} for x, v in zip(CURVE_GRID, y)]
    return pd.DataFrame(out)


def plot(settings, selected, path, margin, xlim=(0.93, 1.012)):
    """The 23.11 figure with the margin of this amendment."""
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.size": 7.5, "axes.linewidth": 0.6})
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    panels = [("KGSF", ALL, "(a) KGSF"), ("KBRD", ALL, "(b) KBRD"), ("KBRD", M.NEAR, "(c) KBRD without near-flat turns")]
    fig, axes = plt.subplots(3, 1, figsize=(3.4, 7.15), sharex=True)
    for ax, (b, sub, title) in zip(axes, panels):
        P, Q = settings[(settings.backbone == b) & (settings.turns == sub)], selected[(selected.backbone == b) & (selected.turns == sub)]
        for s, (col, ls, mk) in T.STYLE.items():
            p = P[P.system == s]
            c = T.pareto(p["Recall@10_retention"], p.F_n5, p.coverage_ok)
            if len(c):
                ax.plot(c[:, 0], c[:, 1], ls=ls, color=col, lw=1.2, zorder=2)
            low = p[~p.coverage_ok & p["Recall@10_retention"].between(*xlim)]
            ax.plot(low["Recall@10_retention"], low.F_n5, "x", color=col, ms=3, mew=0.7, alpha=0.8, zorder=1)
            for x, y, r in zip(Q[Q.system == s]["Recall@10_retention"], Q[Q.system == s].F_n5, Q[Q.system == s].r):
                main = r == M.R_PRIMARY
                ax.plot(x, y, mk, color=col, mfc=col if main and ls == "-" else "white", ms=5.5 if main else 3.2, mew=0.9, zorder=4 if main else 3)
        ax.plot(1, P[P.system == M.BB].F_n5.iloc[0], "*", color="black", ms=7, zorder=5)
        ax.axhline(margin, color="0.55", lw=0.6, ls=":")
        ax.set_yscale("log"); ax.set_xlim(*xlim); ax.set_ylabel("$F$ (log scale, lower is fairer)")
        ax.set_title(title, fontsize=8, loc="left"); ax.grid(color="0.92", lw=0.5); ax.set_axisbelow(True)
        for e in ("top", "right"):
            ax.spines[e].set_visible(False)
    axes[-1].set_xlabel("Realised Recall@10 retention")
    h = [Line2D([], [], color=c, ls=l, marker=m, ms=4.5, mfc=c if l == "-" else "white", lw=1.2, label=s) for s, (c, l, m) in T.STYLE.items()]
    h += [Line2D([], [], color="black", marker="*", ls="", ms=6, label=M.BB), Line2D([], [], color="0.4", marker="x", ls="", ms=4, label="Coverage below backbone"),
          Line2D([], [], color="0.55", ls=":", lw=0.8, label=f"$F$ margin ({margin:.2f})")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=6.8)
    fig.tight_layout(rect=(0, 0.98 / 7.15, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def reproduce(files):
    """Old labels, grid and margin: every shared table must equal the saved 23.11 files."""
    n, k = {}, ["backbone", "turns", "r"]
    rd = lambda f: pd.read_csv(SAVED / f"{f}.csv", float_precision="round_trip")
    s = rd("all_settings"); s = s[s.system != M.CFSH]
    m = files["all_settings"]; m = m[m.analysis == "main"]
    n["settings"] = M.same_values(m, s, ["backbone", "turns", "system", "seed", "omega", "strength"], ["F_n5", "F_n3", "covered_n5", "worst_theta_min_n5", *M.UT, "coverage_ok", "labelled_exposure_share"], "settings", 1e-9)
    c = ["F_x_n5", "F_y_n5", "d_F_n5", "d_F_n5_lo", "d_F_n5_hi", "d_Recall@10", "d_Recall@10_lo", "d_Recall@10_hi", "label_F", "label_Recall", "p_raw"]
    n["main"] = M.same_values(files["main_comparison"], rd("main_comparison"), k, c, "main comparison", 1e-9)
    s = rd("baseline_contrasts"); s = s[s.contrast.isin(files["baseline_contrasts"].contrast)]
    n["baselines"] = M.same_values(files["baseline_contrasts"], s, [*k, "contrast"], c, "baselines", 1e-9)
    n["leave one fold out"] = M.same_values(files["leave_one_fold_out"], rd("leave_one_fold_out"), [*k, "left_out_fold"], c, "leave one fold out", 1e-9)
    for f in ("theta_min", "by_level"):
        n[f] = M.same_values(files[f], rd(f), [*k, "contrast", "metric"], ["x", "y", "difference", "lo", "hi"], f, 1e-9)
    n["replacement"] = M.same_values(files["replacement_steps"], rd("unlabelled_replacement"), [*k, "system"], ["F_backbone", "F_step1_L_for_L", "F_step2_all_swaps", "F_final_order", "share_unlabelled_replaced"], "replacement", 1e-9)
    s = rd("main_table"); s = s[s.system != M.CFSH]
    n["main table"] = M.same_values(files["main_table"], s, [*k, "system"], ["F_n5", *M.UT, "Recall@10_old_count", "labelled_exposure_share", "fallback_folds"], "main table", 1e-9)
    s = rd("interpolated_curves"); s = s[s.system != M.CFSH]
    n["curves"] = M.same_values(files["interpolated_curves"], s, ["backbone", "turns", "system", "recall_retention"], ["F_n5"], "curves", 1e-9)
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--run13", type=Path, default=E13.OUT)
    ap.add_argument("--lists", type=Path, default=E13.LISTS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--reproduce-old", action="store_true")
    a = ap.parse_args()
    test, local = a.smoke or a.reproduce_old, a.lists.parent / "experiment_23_14_lists"
    if a.out.exists() or local.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out} or {local}")
    if test and (a.out == OUT or a.lists == E13.LISTS):
        raise ValueError("--smoke and --reproduce-old need their own folders")
    t0, info = time.time(), E13.amendment_info()
    man = json.loads((a.run13 / "experiment_manifest.json").read_text(encoding="utf-8"))
    L = M.load_labels("old" if a.reproduce_old else "new")
    cfg = M.config(L.name, a.smoke)
    if (man["labels"], man["smoke"], man["label_file_sha256"], tuple(man["config"]["lams"])) != (L.name, a.smoke, L.sha256, cfg["lams"]):
        raise ValueError("the 23.13 run used another configuration")
    structs = M.variants(L) if L.name == "new" else {}
    a.out.mkdir(parents=True); local.mkdir(parents=True)
    sys.stdout = tee = E10.Tee(a.out / "console_output.log")
    print("amendment", info, "\nEXPLORATORY development run, labels:", L.name, "margin:", L.margin)
    print("structures (genres, cells):", {k: (len(s.categories), s.n_cells) for k, s in structs.items()})
    studies, sha = [], {}
    for b in A.BACKBONES:
        st = Tradeoff(b, L, cfg, (ALL, M.NEAR), a.smoke, structs)
        st.load_arms(a.lists, man["local_lists_sha256"])
        add_backbone(st)
        loaded = {k: st.V[k] for k in st.V if k[0] == "main" and k[2] == M.BB}
        st.execute([(v, sub, s, 0) for v in st.structs for sub in st.sets for s in ((*OTHERS, M.BB) if v == "main" else CTRL)], a.workers)
        if not all(np.array_equal(st.V[k], v) for k, v in loaded.items()):
            raise RuntimeError("the backbone differs from 23.13")
        t1 = time.time()
        st.run()
        for name, rows in st.out["lists"]:
            f = local / f"{name}.npz"
            np.savez_compressed(f, **rows); sha[f.name] = X.sha256(f)
        st.per_fold, st.pooled = st.settings()
        print(f"{b}: turns {len(st.full)}, targets {st.counts}, passes {st.passes}, grid {st.t_run:.0f} s, analysis {time.time() - t1:.0f} s", flush=True)
        if a.smoke:
            print(f"{b}: {M.pool_checks(st, [(s, 1.0, v) for s in OTHERS for v in ((.01, .5, .9) if s in (T.XC, T.XP) else (.01, 4., 256.))])} pool checks passed")
        studies.append(st)
    flat = lambda k: pd.DataFrame([r for st in studies for r in st.out[k]])
    cat = lambda k: pd.concat([x for st in studies for x in st.out[k]], ignore_index=True)
    theta, var, P = flat("theta"), flat("variants"), pd.concat([st.pooled for st in studies], ignore_index=True)
    lvl, main_c = theta.metric.str.contains("_L"), flat("main")
    files = {"all_settings": P, "all_settings_by_fold": pd.concat([st.per_fold for st in studies], ignore_index=True), "selected_settings": pd.DataFrame([r for st in studies for r in st.selected]),
             "main_table": cat("tables"), "main_table_by_fold": cat("by_fold"), "main_comparison": main_c, "baseline_contrasts": flat("baseline"), "leave_one_fold_out": flat("lofo"),
             "labelled_only_contrasts": flat("labelled"), "replacement_steps": flat("replace"), "theta_min": theta[~lvl], "by_level": theta[lvl],
             "sensitivity_nmin3": main_c[["backbone", "turns", "r", "contrast", "F_x_n3", "F_y_n3", "shared_n3", "d_F_n3", "d_F_n3_lo", "d_F_n3_hi"]], "interpolated_curves": curves(P)}
    if len(var):
        joint = var.analysis.str.startswith("without set")
        single = var.analysis.str.startswith("without ") & ~joint
        res = flat("rescored"); rj = res.analysis.str.startswith("without set")
        files.update({"sensitivity_group_sizes": var[var.analysis == "coverage_corrected"], "sensitivity_imdb": var[var.analysis == "imdb"].drop(columns=["label_F", "label_Recall"], errors="ignore"),
                      "sensitivity_genres_single": pd.concat([var[single], res[~rj]], ignore_index=True), "sensitivity_genres_joint": pd.concat([var[joint], res[rj]], ignore_index=True)})
    if a.reproduce_old:
        print("equal to the saved 23.11 files:", reproduce(files), flush=True)
    for k, v in files.items():
        v.to_csv(a.out / f"{k}.csv", index=False)
    MT = files["main_table"]
    plot(P[P.analysis == "main"], MT[MT.system.isin(SYSTEMS)], a.out / "fig_tradeoff.pdf", L.margin)
    lab = {"backbone": "Backbone", "turns": "Turns", "r": "$r$", "d_F_n5": r"$\Delta F$", "d_F_n5_lo": "low", "d_F_n5_hi": "high", "label_F": "$F$ label",
           "d_Recall@10": r"$\Delta$R@10", "d_Recall@10_lo": "low", "d_Recall@10_hi": "high", "label_Recall": "R@10 label"}
    (a.out / "tables.tex").write_text(
        E10.tex(MT[MT.r == 0.97], {"backbone": "Backbone", "system": "System", "turns": "Turns", "F_n5": "$F$", "covered_n5": "Cat.", "mean_theta_min_n5": r"mean $\theta_{\min}$", "worst_theta_min_n5": r"worst $\theta_{\min}$",
                "Recall@10": "R@10", "NDCG@10": "N@10", "MRR@10": "MRR@10", "Recall@10_retention": "R ret.", "labelled_exposure_share": "Lab. share"},
                "Cross-fitted results at $r=.97$ with MovieLens labels (exploratory, development data).", "tab:2314main") +
        E10.tex(main_c, lab, "Relative shortfall minus Cat-FairCo with MovieLens labels (exploratory). Negative $\\Delta F$ favours Relative shortfall.", "tab:2314cmp"), encoding="utf-8")
    if test:
        print("test run finished, rows:", {k: len(v) for k, v in files.items()})
    else:
        pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 500, "display.float_format", "{:.4f}".format)
        keep = ["backbone", "turns", "r", "contrast", "F_x_n5", "F_y_n5", "shared_n5", "d_F_n5", "d_F_n5_lo", "d_F_n5_hi", "label_F", "d_Recall@10", "d_Recall@10_lo", "d_Recall@10_hi", "label_Recall", "fallback_folds_x", "fallback_folds_y"]
        for k in ("main_comparison", "baseline_contrasts", "labelled_only_contrasts"):
            print(f"\n{k.upper()}\n", files[k][keep].to_string(index=False))
        print("\nREPLACEMENT\n", files["replacement_steps"].iloc[:, :14].to_string(index=False))
        for k in ("theta_min", "by_level"):
            print(f"\n{k.upper()}\n", files[k].to_string(index=False))
    X.write_manifest(a.out, "23.14_tradeoff_movielens", Path(__file__), {
        "amendment": info, "exploratory": True, "smoke": a.smoke, "reproduce_old": a.reproduce_old, "labels": L.name, "label_file_sha256": L.sha256,
        "imdb_file_sha256": X.sha256(M.IMDB_FILE) if structs else None, "split_scored": "validation warm + tune only", "heldout_loaded": False, "test_loaded": False,
        "config": {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()}, "folds": A.N_FOLDS, "fold_seed": A.FOLD_SEED, "bootstrap_seed": SEED_BOOT, "retention": list(M.R_ALL),
        "F_margin": L.margin, "recall_margin": A.RECALL_MARGIN, "near_flat_std": A.FLAT_STD, "targets": {st.b: st.counts for st in studies}, "lists_from_23_13": man["local_lists_sha256"], "local_lists_sha256": sha,
        "manifest_23_13_sha256": X.sha256(a.run13 / "experiment_manifest.json"), "structures": {k: [len(s.categories), s.n_cells] for k, s in structs.items()},
        "kbrd_inputs_sha256": {k: X.sha256(v) for k, v in KB.KBRD_PATHS.items()}, "workers": a.workers, "passes": {st.b: st.passes for st in studies}, "deviations": [], "runtime_s": round(time.time() - t0, 1)})
    print(f"runtime {time.time() - t0:.0f} s, output {a.out}")
    tee.flush()


if __name__ == "__main__":
    main()
