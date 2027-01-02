#!/usr/bin/env python
"""Experiment 23.25: one test of the budgeted gradient correction against Cat-FairCo (exploratory).

Follows docs/AMENDMENT_6_BUDGETED_CORRECTION.md, written before any run on ReDial data.
Warm + tune validation only, movies already mentioned removed as in 23.23, r = .97. No training, no held-out or test data.

Smoke: .venv/Scripts/python.exe 23_25_budgeted_correction.py --smoke --out <scratch folder>   (checks and timing only)
Check: add --check-only    (full data; pools and the baselines against the saved 23.23 values; nothing new is computed)
Run:   .venv/Scripts/python.exe 23_25_budgeted_correction.py                                  (once)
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

import numpy as np
import pandas as pd

from revised_faircrs import ablation_2310 as A
from revised_faircrs import budgeted_2325 as Q
from revised_faircrs import experiment as X
from revised_faircrs import kbrd_2309 as KB
from revised_faircrs import movielens_2313 as M
from revised_faircrs import repeated_2323 as P

E10 = importlib.import_module("23_10_kg_ablation_matched_utility")   # Tee (unchanged)
E13 = importlib.import_module("23_13_kg_ablation_movielens")         # paths and seeds of 23.13
E23 = importlib.import_module("23_23_repeated_movies")               # pools after removal, with their checks
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_25_budgeted_correction"
ALL, r97, OLD = "all", M.R_PRIMARY, (M.BB, M.RS, M.CF)
PAIRS = ((Q.GB, M.CF, "main"), (Q.GB, Q.GP, "budget against a tuned fixed price"), (Q.GB, Q.CR, "gradient against Cat-FairCo on the same relevance"), (Q.GBK, Q.GB, "graph, with correction"),
         (Q.RK, M.BB, "graph and calibration, without correction"), (Q.GB, M.RS, "against relative shortfall"), (Q.GB, M.BB, "against the backbone"), (Q.CR, M.CF, "calibrated relevance inside Cat-FairCo"))


class Test:
    """One backbone on the pools without mentioned movies."""

    def __init__(self, b, L, cfg, man, smoke, workers):
        c = E23.Check(b, L, cfg, man, smoke, workers)                              # stops if the pools without removal differ from the frozen pools
        self.b, self.L, self.cfg, self.smoke, self.workers = b, L, cfg, smoke, workers
        self.st, self.named, self.pool = c.new, c.named, c.pool_new
        if any(len(t.rows) != P.POOL for t in self.st.full):
            raise RuntimeError("a pool is smaller than 500")

    def baselines(self):
        """Backbone, relative shortfall and Cat-FairCo; must equal 23.23."""
        st = self.st
        with Pool(self.workers, P.init_arms, (st.S, st.S3, self.pool, st.sets, self.cfg)) as pool:
            for (sub, s), V, L in pool.imap_unordered(P.arm_task, [(sub, s) for sub in st.sets for s in OLD]):
                st.V["main", sub, s, 0], st.L["main", sub, s, 0] = V, L
        st.selected = []
        self.picks = {(sub, s): [0] * A.N_FOLDS if s == M.BB else st.pick("main", sub, s, 0, r97) for sub in st.sets for s in OLD}
        if self.smoke:
            return
        t = pd.read_csv(E23.OUT / "main_table.csv", float_precision="round_trip").set_index(["backbone", "turns", "system"])
        for (sub, s), p in self.picks.items():
            V = sum(st.V["main", sub, M.BB if i is None else s, 0][0 if i is None else i, j] for j, i in enumerate(p))
            m = A.summarize(V, st.S, st.S3)
            if any(abs(m[k][0] - t.loc[(self.b, sub, s), k]) > 1e-9 for k in ("F_n5", "F_n3", *M.UT)):
                raise RuntimeError(f"{self.b} {sub} {s} differs from the saved 23.23 values")
        print(f"{self.b}: backbone, relative shortfall and Cat-FairCo equal the saved 23.23 values", flush=True)

    def new_systems(self):
        t0, st, S = time.time(), self.st, self.L.S
        fits, runs = Q.tasks(list(st.sets))
        with Pool(self.workers, Q.init, (S, st.S3, st.full, st.sets, self.smoke)) as pool:
            out = list(pool.imap_unordered(Q.fit_task, fits))
            self.coef, self.n_fit = {k: c for k, c, _ in out}, {k: n for k, _, n in out}
            t1 = time.time()
            self.res = {k: v for k, *v in pool.imap_unordered(Q.run_task, [((sub, s, k, o), self.coef[sub, o, s in Q.WITH_KG]) for sub, s, k, o in runs], chunksize=2)}
        for s, out, eps in ((Q.GB, (0,), 13), (Q.GBK, (0,), 22)):                  # fast code against Algorithm 1 written step by step
            e = Q.EPS[eps]
            i, coef, ref = Q.grid(s, self.smoke).index(e), self.coef[ALL, out, s in Q.WITH_KG], Q.Reference(S, e)
            T = [st.full[x] for x in st.sets[ALL][0]][:60]
            lists = [t.rows[ref.step(t.rows, Q.rho_of(Q.features(t), coef))] for t in T]
            if not np.array_equal(np.stack(lists), self.res[ALL, s, 0, out][1][i][:60]):
                raise RuntimeError("fast code differs from the reference of the method")
        for sub in st.sets:
            for s in Q.NEW:
                parts = [self.res[sub, s, k, (k,)] for k in range(A.N_FOLDS)]
                st.V["main", sub, s, 0], st.L["main", sub, s, 0] = np.stack([p[0] for p in parts], axis=1), [p[1] for p in parts]
                self.picks[sub, s] = [0] * A.N_FOLDS if s == Q.RK else [Q.pick(self.res, sub, s, st.V["main", sub, M.BB, 0][0], S, st.S3, j, r97, self.smoke) for j in range(A.N_FOLDS)]
        self.sequences = sum(len(Q.grid(s, self.smoke)) for _, s, _, _ in runs)
        print(f"{self.b}: {len(fits)} fits converged in {t1 - t0:.0f} s, {self.sequences} sequences in {time.time() - t1:.0f} s, method equals its reference", flush=True)

    def analyse(self) -> dict:
        st, S, out = self.st, self.L.S, {k: [] for k in ("contrasts", "main_table", "main_table_by_fold", "theta_by_level", "selected_settings", "coefficients", "all_settings")}
        for sub in st.sets:
            turns, idx, head = st.turns(sub), [i for f in st.sets[sub] for i in f], {"backbone": self.b, "turns": sub, "r": r97}
            rows = {s: st.rows("main", sub, s, 0, self.picks[sub, s]) for s in (*OLD, *Q.NEW)}
            for s, l in rows.items():
                if np.take_along_axis(self.named[idx], l.astype(int), axis=1).any():
                    raise RuntimeError(f"a mentioned movie is displayed: {s}")
            fb = {s: sum(i is None for i in self.picks[sub, s]) for s in rows}
            gb = M.Boot(turns, st.as_lists(rows), [st.S, st.S3], self.cfg["reps"], E13.SEED_BOOT)
            pooled, folds, _ = st.tables(head, turns, rows, fb, gb)
            out["main_table"].append(pooled); out["main_table_by_fold"].append(folds)
            for x, y, what in PAIRS:
                out["contrasts"].append({**head, "comparison": what, "x": x, "y": y, **gb.group_contrast(x, y), "display_change": A.display_change(turns, list(st.cat[rows[x]]), list(st.cat[rows[y]]), S)})
            for y in (M.CF, M.BB):
                out["theta_by_level"] += [{**head, "x": Q.GB, "y": y, **t} for t in gb.theta_contrast(Q.GB, y)]
            b0 = A.summarize(st.V["main", sub, M.BB, 0].sum(axis=1), st.S, st.S3)
            for s in (*OLD[1:], *Q.NEW):
                g = [v for _, v in M.grid(s, self.cfg)] if s in OLD else Q.grid(s, self.smoke)
                m = A.summarize(st.V["main", sub, s, 0].sum(axis=1), st.S, st.S3)
                out["all_settings"].append(pd.DataFrame({**head, "system": s, "strength": g, **m, **{f"{u}_retention": m[u] / b0[u][0] for u in M.UT}, "coverage_ok": m["covered_n5"] >= b0["covered_n5"][0]}))
                for j, i in enumerate(self.picks[sub, s]):
                    out["selected_settings"].append({**head, "system": s, "fold": j, "strength": 0.0 if i is None else g[i], "fallback_backbone": i is None, "at_edge": s != Q.RK and i in (0, len(g) - 1),
                                                     "estimated_utility_given_up": np.nan if s in OLD or i is None else self.res[sub, s, j, (j,)][2][i]})
            out["coefficients"] += [{**head, "folds_left_out": " ".join(map(str, o)), "with_kg": kg, "targets_used": self.n_fit[t, o, kg], "a_score": c[0], "a_kg": c[1], "a_rank": c[2]} for (t, o, kg), c in sorted(self.coef.items()) if t == sub]
        return {k: pd.concat(v, ignore_index=True) if isinstance(v[0], pd.DataFrame) else pd.DataFrame(v) for k, v in out.items()}


def readings(C, margin):
    """Holm over the two main contrasts per version; the reading per backbone and the decision (20.5)."""
    rows = []
    for sub in (ALL, M.NEAR):
        F = C[(C.comparison == "main") & (((C.backbone == "KGSF") & (C.turns == ALL)) | ((C.backbone == "KBRD") & (C.turns == sub)))].to_dict("records")
        if len(F) != 2:
            raise RuntimeError("expected two main contrasts")
        for q, p in zip(F, A.holm([q["p_raw"] for q in F])):
            q.update(analysis=sub, p_holm=p)
            rows.append({"analysis": sub, "reading": Q.reading(q, margin), **q})
    at = {(q["backbone"], q["turns"]): q["reading"] for q in rows if not (q["backbone"] == "KGSF" and q["analysis"] == M.NEAR)}
    return pd.DataFrame(rows), Q.decision(at)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    t0, info, L = time.time(), Q.amendment_info(), M.load_labels("new")
    cfg, man = M.config("new", a.smoke), json.loads((E13.OUT / "experiment_manifest.json").read_text(encoding="utf-8"))
    if man["smoke"] or man["label_file_sha256"] != L.sha256 or tuple(man["config"]["lams"]) != M.LAMS:
        raise ValueError("the 23.13 run used another configuration")
    if a.check_only:
        for b in A.BACKBONES:
            Test(b, L, cfg, man, False, a.workers).baselines()
        return
    if a.smoke and a.out.resolve() == OUT:
        raise ValueError("--smoke needs its own --out")
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    a.out.mkdir(parents=True)
    sys.stdout = tee = E10.Tee(a.out / "console_output.log")
    print("amendment", info, "\nEXPLORATORY; margin:", L.margin)
    parts, sequences = [], {}
    for b in A.BACKBONES:
        t = Test(b, L, cfg, man, a.smoke, a.workers)
        t.baselines(); t.new_systems()
        parts.append(t.analyse()); sequences[b] = t.sequences
    files = {k: pd.concat([p[k] for p in parts], ignore_index=True) for k in parts[0]}
    files["readings"], verdict = readings(files["contrasts"], L.margin)
    for k, v in files.items():
        v.to_csv(a.out / f"{k}.csv", index=False)
    if a.smoke:
        print("smoke run finished, rows:", {k: len(v) for k, v in files.items()})
    else:
        pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 200, "display.float_format", "{:.4f}".format)
        d = ["F_x_n5", "F_y_n5", "d_F_n5", "d_F_n5_lo", "d_F_n5_hi"]
        u = ["d_Recall@10", "d_Recall@10_lo", "d_Recall@10_hi"]
        cols = {"readings": ["analysis", "backbone", "turns", "reading", *d, "p_holm", *u], "contrasts": ["backbone", "turns", "x", "y", *d, *u, "display_change"],
                "main_table": ["backbone", "turns", "system", "F_n5", "mean_theta_min_n5", "covered_n5", *M.UT, "Recall@10_retention", "NDCG@10_retention", "labelled_exposure_share", "hits_L1", "hits_L2", "hits_L3", "fallback_folds"],
                "selected_settings": list(files["selected_settings"].columns), "coefficients": list(files["coefficients"].columns)}
        for k, c in cols.items():
            v = files[k][files[k].folds_left_out.str.len() == 1] if k == "coefficients" else files[k]
            print(f"\n{k.upper()}\n", v[c].to_string(index=False))
        print("\nDECISION:", verdict)
    X.write_manifest(a.out, "23.25_budgeted_correction", Path(__file__), {
        "amendment": info, "exploratory": True, "designed_after_seeing": "all results up to 23.24", "smoke": a.smoke, "decision": None if a.smoke else verdict, "label_file_sha256": L.sha256,
        "split_scored": "validation warm + tune only", "heldout_used": False, "test_loaded": False, "retention": r97, "folds": A.N_FOLDS, "fold_seed": A.FOLD_SEED, "bootstrap_seed": E13.SEED_BOOT, "bootstrap_replicates": cfg["reps"],
        "method": {"v0": Q.V0, "eta": Q.ETA, "first_price": Q.LAM1, "prices_before_zero": Q.BACKOFF, "kappa": "1/log2(1+rank)"}, "grids": {"lambda of 23.13": list(cfg["lams"]), **{s: list(Q.grid(s, a.smoke)) for s in Q.NEW}},
        "F_margin": L.margin, "recall_margin": A.RECALL_MARGIN, "full_scores_sha256": {b: X.sha256(v[0]) for b, v in P.SCORES.items()}, "kbrd_inputs_sha256": {k: X.sha256(v) for k, v in KB.KBRD_PATHS.items()},
        "manifest_23_23_sha256": X.sha256(E23.OUT / "experiment_manifest.json"), "workers": a.workers, "sequences": sequences, "deviations": [], "runtime_s": round(time.time() - t0, 1)})
    print(f"runtime {time.time() - t0:.0f} s, output {a.out}")
    tee.flush()


if __name__ == "__main__":
    main()
