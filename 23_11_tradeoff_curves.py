#!/usr/bin/env python
"""Experiment 23.11: trade-off curves, and Relative shortfall against Cat-FairCo (exploratory).

Follows docs/PROTOCOL_23_10_to_23_12.md, Section 13.1 as changed by Amendment 1 (Section 15).
Warm + tune validation only, the five folds of 23.10. No held-out or test data are loaded.

Run:   .venv/Scripts/python.exe 23_11_tradeoff_curves.py
Smoke: add --smoke --out <scratch folder>  (few conversations; prints checks and timing, no effects)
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
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from revised_faircrs import ablation_2310 as A
from revised_faircrs import experiment as X
from revised_faircrs import groups
from revised_faircrs import heldout_2308 as H
from revised_faircrs import kbrd_2309 as KB
from revised_faircrs import tradeoff_2311 as T
from revised_faircrs.targets_2310 import dedupe_targets, target_counts

E10 = importlib.import_module("23_10_kg_ablation_matched_utility")   # Tee, tex, protocol_info (unchanged)
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_11_tradeoff"
SAVED = ROOT / "results_revised_23" / "experiment_23_10_kg_ablation"
R_ALL = (0.99, 0.98, 0.97, 0.95)
CURVE_GRID = np.round(np.arange(0.95, 1.0001, 0.01), 2)
SEED_BOOT = 23110
UT = ("Recall@10", "NDCG@10", "MRR@10")
NEAR = "near_flat_removed"


def config(smoke):
    if smoke:
        return {"lams": (1.0, 4.0, 16.0), "omegas": (0.0, 0.5), "gammas": (0.1, 0.4, 0.8), "seeds": (1, 2), "reps": 100}
    return {"lams": A.LAMS, "omegas": A.OMEGAS, "gammas": T.GAMMAS, "seeds": tuple(range(1, 21)), "reps": 2000}


# ----------------------------------------------------------------------------- workers
_G = {}


def _init(backbone, S, S3, G, sets, cfg):
    _G.update(b=backbone, S=S, S3=S3, G=G, sets=sets, cfg=cfg, lab=A.comparable(S, np.arange(len(S.catalog))))


def _run(task):
    """All settings of one system on every fold: metric vectors, displayed rows, labelled exposure."""
    sub, system, seed = task
    S, S3 = _G["S"], _G["S3"]
    folds = [[p[1 if system in T.LEVEL_LAYOUT else 0] for p in f] for f in _G["sets"][sub]]
    if seed:
        folds = [A.with_kappa(f, seed, _G["b"], False) for f in folds]
    gr = T.grid(system, _G["cfg"])
    V = np.zeros((len(gr), len(folds), S.n_cells + S3.n_cells + 4))
    N = np.zeros((len(gr), len(folds), 2))
    L = [np.zeros((len(gr), len(f), A.K), dtype=np.int16) for f in folds]
    for i, (o, l) in enumerate(gr):
        for j, f in enumerate(folds):
            res = T.run_system(system, f, S, _G["G"], o, l)
            R = np.stack(res.rows)
            V[i, j], L[j][i] = A.fold_vector(f, res, S, S3), R
            N[i, j] = (_G["lab"][R] @ A.W).sum(), len(R) * A.W.sum()
    return task, V, L, N


# ----------------------------------------------------------------------------- one backbone
class Study:
    def __init__(self, backbone, S, S3, G, cfg, workers, smoke):
        self.b, self.S, self.S3, self.G, self.cfg = backbone, S, S3, G, cfg
        self.cat = np.asarray(S.catalog)
        full = A.load_turns(backbone, S)
        if (len(full), len({t.conv for t in full})) != (1794, 707):
            raise ValueError("unexpected turn/conversation counts")
        self.fold_of = A.assign_folds(t.conv for t in full)
        saved = pd.read_csv(SAVED / "folds.csv")
        if dict(zip(saved.conv_id, saved.fold)) != self.fold_of:
            raise ValueError("folds differ from 23.10")
        if smoke:
            keep = {c for j in range(A.N_FOLDS) for c in sorted(c for c, f in self.fold_of.items() if f == j)[:15]}
            full = [t for t in full if t.conv in keep]
        self.full, self.counts = full, target_counts(full)
        self.listed = {t.sid: list(t.targets) for t in full}
        pools = [T.prepare(t, S, G) for t in dedupe_targets(full)]
        rules = {"all": lambda t: True}
        if any(t.flat for t in full):
            rules[NEAR] = lambda t: not t.flat
        self.sets = {k: [[p for p in pools if self.fold_of[p[0].conv] == j and f(p[0])] for j in range(A.N_FOLDS)] for k, f in rules.items()}
        tasks = [(sub, T.CFSH, s) for sub in self.sets for s in cfg["seeds"]] + [(sub, s, 0) for sub in self.sets for s in (*T.SYSTEMS, T.BB)]
        self.V, self.L, self.N = {}, {}, {}
        t0 = time.time()
        with Pool(workers, _init, (backbone, S, S3, G, self.sets, cfg)) as pool:
            for task, V, L, N in pool.imap_unordered(_run, tasks):
                self.V[task], self.L[task], self.N[task] = V, L, N
        self.passes, self.t_run = sum(len(T.grid(s, cfg)) for _, s, _ in tasks), time.time() - t0
        self.out = {k: [] for k in ("settings", "pooled", "selected", "tables", "by_fold", "main", "theta", "baseline", "placebo", "lofo", "replace", "curves", "lists")}

    def turns(self, sub):
        return [p[0] for f in self.sets[sub] for p in f]

    # ---- every setting
    def all_settings(self):
        for (sub, sysn, seed), V in self.V.items():
            gr, N = T.grid(sysn, self.cfg), self.N[sub, sysn, seed]
            b = self.V[sub, T.BB, 0].sum(axis=1)
            head = {"backbone": self.b, "turns": sub, "system": sysn, "seed": seed}
            par = {"omega": [g[0] for g in gr], "strength": [g[1] for g in gr]}
            for j in range(A.N_FOLDS):
                self.out["settings"].append(pd.DataFrame({**head, "fold": j, **par, **A.summarize(V[:, j], self.S, self.S3), "pairs": V[:, j, -1],
                                                          "labelled_exposure_share": N[:, j, 0] / N[:, j, 1]}))
            P, b0 = V.sum(axis=1), A.summarize(b, self.S, self.S3)
            m = A.summarize(P, self.S, self.S3)
            D, _, C = H._cat_terms(P[:, :self.S.n_cells], self.S)
            Db, _, Cb = H._cat_terms(b[:, :self.S.n_cells], self.S)
            sh, N = C & Cb, N.sum(axis=1)
            ok = m["covered_n5"] >= b0["covered_n5"][0]
            self.out["pooled"].append(pd.DataFrame({**head, **par, **m, "F_shared_with_backbone": H._shared_mean(D, sh),
                                                    "F_backbone_same_categories": H._shared_mean(np.repeat(Db, len(D), 0), sh),
                                                    **{f"{u}_retention": m[u] / b0[u][0] for u in UT}, "coverage_ok": ok, "labelled_exposure_share": N[:, 0] / N[:, 1]}))
            if sysn != T.BB:
                y = A.interpolate_curve(m["Recall@10"] / b0["Recall@10"], m["F_n5"], ok, CURVE_GRID)
                self.out["curves"] += [{**head, "recall_retention": x, "F_n5": v} for x, v in zip(CURVE_GRID, y)]

    def check_saved(self):
        """Every per-fold value of the shared systems must equal 23.10."""
        saved = pd.read_csv(SAVED / "all_settings_by_fold.csv", float_precision="round_trip")
        mine, n = pd.concat(self.out["settings"], ignore_index=True), 0
        cols = [c for c in saved.columns if c[:2] in ("F_", "me", "wo", "co") or c in (*UT, "pairs")]
        for new, old in T.SAVED_NAME.items():
            for sub in self.sets:
                a = mine[(mine.system == new) & (mine.turns == sub)].sort_values(["fold", "omega", "strength"])
                b = saved[(saved.backbone == self.b) & (saved.arm == old) & (saved.turns == sub)].sort_values(["fold", "omega", "lambda"])
                if not len(b):      # Cat-FairCo arms were not run without near-flat turns in 23.10
                    continue
                if len(a) != len(b) or not np.allclose(a[cols].to_numpy(float), b[cols].to_numpy(float), rtol=0, atol=1e-12, equal_nan=True):
                    raise RuntimeError(f"{self.b} {new} {sub}: differs from the saved 23.10 values")
                n += len(b)
        return n

    # ---- cross-fitted selection
    def pick(self, sub, sysn, seed, r):
        V, V0, gr = self.V[sub, sysn, seed], self.V[sub, T.BB, 0], T.grid(sysn, self.cfg)
        om, st, out = [g[0] for g in gr], [g[1] for g in gr], []
        for j in range(A.N_FOLDS):
            rest = [k for k in range(A.N_FOLDS) if k != j]
            i = A.select(V[:, rest].sum(axis=1), V0[:, rest].sum(axis=1), om, st, self.S, self.S3, r)
            out.append(i)
            self.out["selected"].append({"backbone": self.b, "turns": sub, "r": r, "system": sysn, "seed": seed, "fold": j,
                                         "omega": np.nan if i is None else om[i], "strength": 0.0 if i is None else st[i], "fallback_backbone": i is None,
                                         "strength_at_edge": i is not None and st[i] in (min(st), max(st))})
        return out

    def rows(self, sub, sysn, seed, picks):
        return np.concatenate([self.L[sub, T.BB, 0][j][0] if i is None else self.L[sub, sysn, seed][j][i] for j, i in enumerate(picks)])

    def analyse(self, sub, r):
        turns, rows, fb = self.turns(sub), {T.BB: self.rows(sub, T.BB, 0, [0] * A.N_FOLDS)}, {T.BB: 0}
        for s, seed in [(s, 0) for s in T.SYSTEMS] + [(T.CFSH, k) for k in self.cfg["seeds"]]:
            p = self.pick(sub, s, seed, r)
            key = f"{s}#{seed}" if seed else s
            rows[key], fb[key] = self.rows(sub, s, seed, p), sum(i is None for i in p)
        lists = {k: list(self.cat[v]) for k, v in rows.items()}
        gb = T.TradeoffBootstrap(turns, lists, [self.S, self.S3], self.cfg["reps"], SEED_BOOT)
        head = {"backbone": self.b, "turns": sub, "r": r}
        seeds = [k for k in rows if "#" in k]

        def contrast(x, y, g=gb):
            ys = [y] if isinstance(y, str) else y
            return T.add_labels({**head, "contrast": f"{x} - {ys[0].split('#')[0]}", "fallback_folds_x": fb[x],
                                 "fallback_folds_y": float(np.mean([fb[k] for k in ys])), **g.group_contrast(x, ys)})
        self.out["main"].append(contrast(T.RS, T.CF))
        self.out["theta"] += [{**head, "contrast": f"{T.RS} - {T.CF}", **t} for t in gb.theta_contrast(T.RS, T.CF)]
        self.out["baseline"] += [contrast(T.RS, y) for y in (T.BB, T.GF, T.XC, T.XP, T.RSKG, T.CFKG)]
        self.out["placebo"] += [contrast(T.CFKG, seeds), contrast(T.CFKG, T.CF)]
        fold = np.array([self.fold_of[t.conv] for t in turns])
        for j in range(A.N_FOLDS):
            ix = np.flatnonzero(fold != j)
            g = T.TradeoffBootstrap([turns[i] for i in ix], {k: [lists[k][i] for i in ix] for k in (T.RS, T.CF)}, [self.S, self.S3], self.cfg["reps"], SEED_BOOT)
            self.out["lofo"].append({"left_out_fold": j, **{k: v for k, v in contrast(T.RS, T.CF, g).items() if not k.startswith("fallback")}})
        lab = A.comparable(self.S, np.arange(len(self.cat)))
        self.out["replace"] += [{**head, "system": s, "fallback_folds": fb[s], **T.replacement(rows[T.BB], rows[s], self.S)} for s in T.SYSTEMS]
        self._tables(head, turns, lists, rows, gb, fb, fold, lab)
        self.out["lists"] += [{**head, "system": s, "source_record_index": t.sid, "conv_id": t.conv, "fold": self.fold_of[t.conv],
                               "top10_movie_ids": json.dumps([int(m) for m in l])} for s in (T.BB, *T.SYSTEMS) for t, l in zip(turns, lists[s])]

    def _tables(self, head, turns, lists, rows, gb, fb, fold, lab):
        convf = np.array([self.fold_of[c] for c in sorted({t.conv for t in turns})])
        for scope in ("pooled", *range(A.N_FOLDS)):
            cm = np.ones(len(convf), bool) if scope == "pooled" else convf == scope
            tm = np.ones(len(turns), bool) if scope == "pooled" else fold == scope
            V = np.stack([np.concatenate([E[0][cm].sum(0), E[1][cm].sum(0), U[cm].sum(0)]) for E, U in gb.aggs.values()])
            M = A.summarize(V, self.S, self.S3)
            D, _, C = H._cat_terms(V[:, :self.S.n_cells], self.S)
            sh = C.all(axis=0)
            df = pd.DataFrame({"system": [k.split("#")[0] for k in gb.aggs], "F_shared": D[:, sh].mean(axis=1) if sh.any() else np.nan, "shared_categories": int(sh.sum()), **M,
                               **{f"{u}_retention": M[u] / M[u][0] for u in UT}, "labelled_exposure_share": [(lab[R[tm]] @ A.W).mean() / A.W.sum() for R in rows.values()],
                               "fallback_folds": list(fb.values())})
            if scope == "pooled":
                df["Recall@10_old_count"] = [np.mean([m in set(map(int, l)) for t, l in zip(turns, ls) for m in self.listed[t.sid]]) for ls in lists.values()]
            g = df.groupby("system", sort=False)
            t = g.mean().reset_index()
            t.insert(1, "runs", g.size().values)
            for c, v in zip(("scope", "r", "turns", "backbone"), (scope, head["r"], head["turns"], head["backbone"])):
                t.insert(0, c, v)
            self.out["tables" if scope == "pooled" else "by_fold"].append(t)

    def run(self):
        for sub in self.sets:
            for r in R_ALL:
                self.analyse(sub, r)


# ----------------------------------------------------------------------------- checks
def smoke_checks(st):
    """Reduced pools give the lists of the full pools, and xQuAD equals the 23.08 implementation."""
    S, G, full, k = st.S, st.G, [], 0
    for t in st.full:
        f = A.copy.copy(t)
        f.sn = T._norm(t.score, "minmax")
        full.append(f)
    pools = [T.prepare(t, S, G) for t in st.full]
    same = lambda a, b: all(np.array_equal(x, y) for x, y in zip(a, b))
    for s in (T.GF, T.XC, T.XP, T.CF, T.RS):
        for v in ((0.1, 0.5, 0.9) if s in (T.XC, T.XP) else (1.0, 16.0, 256.0)):
            red = T.run_system(s, [p[1 if s in T.LEVEL_LAYOUT else 0] for p in pools], S, G, 1.0, v).lists
            assert same(red, T.run_system(s, full, S, G, 1.0, v).lists), (s, v); k += 1
            if s in (T.XC, T.XP):
                ctx = SimpleNamespace(S=S, G=G, split={"x": st.full}, base={"x": None}, evaluate=lambda *a: {})
                assert same(red, H.run_xquad(ctx, "x", "category_cells" if s == T.XC else "S3_3level", v)["_lists"]), (s, v); k += 1
    print(f"{st.b}: {k} list checks passed on {len(full)} turns")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    if a.smoke and a.out == OUT:
        raise ValueError("--smoke needs its own --out")
    t0, cfg, prot = time.time(), config(a.smoke), E10.protocol_info()
    S, S3 = A.load_structures()
    if np.bincount([S.cells[k][1] for k in T.smallest_cells(S)], minlength=3).tolist() != [0, 6, 8]:
        raise ValueError("smallest cells differ from Section 15.4")
    from revised_faircrs import data
    catalog, freq, _ = groups.load_catalog(data.PATHS["catalog"], data.PATHS["profiles"])
    G = groups.build_global_structure(catalog, freq, "S3")
    a.out.mkdir(parents=True)
    sys.stdout = tee = E10.Tee(a.out / "console_output.log")
    print("protocol", prot, "\nEXPLORATORY: pooled values of the main comparison were known from 23.10")
    studies = []
    for b in A.BACKBONES:
        st = Study(b, S, S3, G, cfg, a.workers, a.smoke)
        t1 = time.time()
        st.all_settings()
        if a.smoke:
            smoke_checks(st)
        else:
            print(f"{b}: {st.check_saved()} per-fold rows equal to 23.10")
        st.run()
        print(f"{b}: turns {len(st.full)}, targets {st.counts}, passes {st.passes}, grid {st.t_run:.0f} s, analysis {time.time() - t1:.0f} s", flush=True)
        studies.append(st)

    def cat(k):
        xs = [x if isinstance(x, pd.DataFrame) else None for st in studies for x in st.out[k]]
        return pd.concat(xs, ignore_index=True) if xs and xs[0] is not None else pd.DataFrame([x for st in studies for x in st.out[k]])
    theta = cat("theta")
    lvl = theta.metric.str.contains("_L")
    files = {"all_settings": cat("pooled"), "all_settings_by_fold": cat("settings"), "selected_settings": cat("selected"), "main_table": cat("tables"),
             "main_table_by_fold": cat("by_fold"), "main_comparison": cat("main"), "theta_min": theta[~lvl], "by_level": theta[lvl],
             "placebo_catfairco": cat("placebo"), "baseline_contrasts": cat("baseline"), "leave_one_fold_out": cat("lofo"),
             "unlabelled_replacement": cat("replace"), "interpolated_curves": cat("curves"), "displayed_lists_selected": cat("lists")}
    for k, v in files.items():
        v.to_csv(a.out / f"{k}.csv", index=False)
    MT = files["main_table"]
    sel = MT[MT.system.isin(T.SYSTEMS)].rename(columns={"Recall@10_retention": "retention"})
    T.plot_tradeoff(files["all_settings"], sel, a.out / "fig_tradeoff.pdf",
                    [("KGSF", "all", "(a) KGSF"), ("KBRD", "all", "(b) KBRD"), ("KBRD", NEAR, "(c) KBRD without near-flat turns")])
    lab = {"backbone": "Backbone", "r": "$r$", "d_F_n5": r"$\Delta F$", "d_F_n5_lo": "low", "d_F_n5_hi": "high", "label_F": "$F$ label",
           "d_Recall@10": r"$\Delta$R@10", "d_Recall@10_lo": "low", "d_Recall@10_hi": "high", "label_Recall": "R@10 label"}
    mc = files["main_comparison"]
    full = mc[mc.turns == "all"]
    (a.out / "tables.tex").write_text(
        E10.tex(MT[(MT.turns == "all") & (MT.r == 0.97)], {"backbone": "Backbone", "system": "System", "F_n5": "$F$", "covered_n5": "Cat.", "mean_theta_min_n5": r"mean $\theta_{\min}$",
                "worst_theta_min_n5": r"worst $\theta_{\min}$", "Recall@10": "R@10", "NDCG@10": "N@10", "MRR@10": "MRR@10", "Recall@10_retention": "R ret.",
                "labelled_exposure_share": "Lab. share"}, "Cross-fitted results at $r=.97$ (exploratory, development data).", "tab:2311main") +
        E10.tex(full, lab, "Relative shortfall minus Cat-FairCo (exploratory). Negative $\\Delta F$ favours Relative shortfall.", "tab:2311cmp"), encoding="utf-8")
    if a.smoke:
        print("smoke finished:", {k: len(v) for k, v in files.items()})
    else:
        pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 500, "display.float_format", "{:.4f}".format)
        keep = ["backbone", "turns", "r", "contrast", "F_x_n5", "F_y_n5", "shared_n5", "d_F_n5", "d_F_n5_lo", "d_F_n5_hi", "label_F", "d_Recall@10", "d_Recall@10_lo",
                "d_Recall@10_hi", "label_Recall", "fallback_folds_x", "fallback_folds_y"]
        for k in ("main_comparison", "placebo_catfairco", "baseline_contrasts"):
            print(f"\n{k.upper()}\n", files[k][keep].to_string(index=False))
        for k in ("theta_min", "by_level"):
            print(f"\n{k.upper()}\n", files[k].drop(columns="contrast").to_string(index=False))
    X.write_manifest(a.out, "23.11_tradeoff_curves", Path(__file__), {
        "protocol": prot, "exploratory": True, "smoke": a.smoke, "split_scored": "validation warm + tune only", "heldout_loaded": False, "test_loaded": False,
        "config": {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()}, "folds": A.N_FOLDS, "fold_seed": A.FOLD_SEED, "bootstrap_seed": SEED_BOOT,
        "retention": list(R_ALL), "F_margin": A.F_MARGIN, "recall_margin": A.RECALL_MARGIN, "near_flat_std": A.FLAT_STD, "targets": {st.b: st.counts for st in studies},
        "checked_against": {f: X.sha256(SAVED / f) for f in ("all_settings_by_fold.csv", "folds.csv")}, "module_sha256": X.sha256(ROOT / "revised_faircrs" / "tradeoff_2311.py"),
        "kbrd_inputs_sha256": {k: X.sha256(v) for k, v in KB.KBRD_PATHS.items()}, "workers": a.workers, "passes": {st.b: st.passes for st in studies},
        "deviations": [], "runtime_s": round(time.time() - t0, 1)})
    print(f"runtime {time.time() - t0:.0f} s, output {a.out}")
    tee.flush()


if __name__ == "__main__":
    main()
