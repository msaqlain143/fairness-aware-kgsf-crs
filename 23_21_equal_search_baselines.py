#!/usr/bin/env python
"""Experiment 23.21: the 23.18 comparisons with 104 settings for every baseline (secondary, unadjusted).

Follows docs/AMENDMENT_4_OTHER_CONVERSATION_PLACEBO.md, Section 18.4. The KG arms come from the saved 23.14
lists. Warm + tune validation only. No held-out or test data are loaded.

Run:   .venv/Scripts/python.exe 23_21_equal_search_baselines.py
Smoke: add --smoke --out <scratch folder>   (a few settings, 100 replicates; prints checks and timing, no effects)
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
from revised_faircrs import dialogue_2320 as D
from revised_faircrs import equal_search_2321 as Q
from revised_faircrs import experiment as X
from revised_faircrs import kbrd_2309 as KB
from revised_faircrs import movielens_2313 as M
from revised_faircrs import tradeoff_2311 as T

E10 = importlib.import_module("23_10_kg_ablation_matched_utility")   # Tee, tex (unchanged)
E14 = importlib.import_module("23_14_tradeoff_movielens")
E18 = importlib.import_module("23_18_kg_arms_vs_baselines")          # paths of the saved lists and results
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_21_equal_search"
KGS = (M.RSKG, M.CFKG)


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
    t0, info, L, cfg = time.time(), D.amendment_info(), M.load_labels("new"), M.config("new", False)
    reps, man = 100 if a.smoke else cfg["reps"], json.loads((E14.OUT / "experiment_manifest.json").read_text(encoding="utf-8"))
    if man["smoke"] or man["label_file_sha256"] != L.sha256:
        raise ValueError("the 23.14 run used another configuration")
    if a.smoke:
        for s in Q.BASE:                                                        # 8 old values, so that the check has something to compare
            Q.GRID[s] = tuple((M.LAMS if s == T.GF else M.GAMMAS)[-8:])
    rt = {"float_precision": "round_trip"}
    F14 = pd.read_csv(E14.OUT / "all_settings_by_fold.csv", **rt)
    F14 = F14[(F14.analysis == "main") & F14.system.isin(Q.BASE)]
    S18 = pd.read_csv(E18.OUT / "kg_vs_baselines.csv", **rt)
    a.out.mkdir(parents=True)
    sys.stdout = tee = E10.Tee(a.out / "console_output.log")
    print("amendment", info, "\nEXPLORATORY, secondary, unadjusted; margin:", L.margin)
    out, per, sel, tab, passes = [], [], [], [], 0
    for b in A.BACKBONES:
        t1 = time.time()
        st = M.Study(b, L, cfg, ("all", M.NEAR), False)
        tasks = [(s, sub, i) for s in Q.BASE for sub in st.sets for i in range(0, len(Q.GRID[s]), Q.CHUNK)]
        got = {}
        with Pool(a.workers, Q.init, (st.full, st.S, st.S3, L.G, st.sets, dict(Q.GRID))) as pool:
            for task, V, R in pool.imap_unordered(Q.run_chunk, tasks):
                got[task] = V, R
        passes += sum(len(v) for v, _ in got.values())
        for sub in st.sets:
            turns = st.turns(sub)
            v0 = np.stack([A.fold_vector([st.full[i] for i in f], type("R", (), {"lists": [st.full[i].ids[:A.K] for i in f], "rows": [st.full[i].rows[:A.K] for i in f]}), st.S, st.S3) for f in st.sets[sub]])[None]
            pick = {}
            for s in Q.BASE:
                g = Q.GRID[s]
                V = np.concatenate([got[s, sub, i][0] for i in range(0, len(g), Q.CHUNK)])
                Lj = [np.stack([l for i in range(0, len(g), Q.CHUNK) for l in [r[j] for r in got[s, sub, i][1]]]) for j in range(A.N_FOLDS)]
                for j in range(A.N_FOLDS):
                    m = A.summarize(V[:, j], st.S, st.S3)
                    per.append(pd.DataFrame({"backbone": b, "turns": sub, "system": s, "strength": g, "fold": j, **{k: m[k] for k in ("F_n5", "covered_n5", "F_n3", *M.UT)}}))
                for r in M.R_ALL:
                    rows, fb = [], 0
                    for j in range(A.N_FOLDS):
                        rest = [k for k in range(A.N_FOLDS) if k != j]
                        i = A.select(V[:, rest].sum(axis=1), v0[:, rest].sum(axis=1), [1.0] * len(g), list(g), st.S, st.S3, r)
                        rows.append(np.stack([st.full[k].rows[:A.K] for k in st.sets[sub][j]]) if i is None else Lj[j][i])
                        fb += i is None
                        old = M.LAMS if s == T.GF else M.GAMMAS
                        sel.append({"backbone": b, "turns": sub, "r": r, "system": s, "fold": j, "strength": 0.0 if i is None else g[i], "fallback_backbone": i is None, "at_edge": i is not None and i in (0, len(g) - 1),
                                    "outside_old_range": i is not None and not min(old) <= g[i] <= max(old), "new_value": i is not None and g[i] not in old})
                    pick[s, r] = np.concatenate(rows), fb
            for r in M.R_ALL:
                f = E18.LISTS / f"{b}_{sub}_r{r}.npz"
                if X.sha256(f) != man["local_lists_sha256"][f.name]:
                    raise ValueError(f"{f.name} differs from the 23.14 manifest")
                with np.load(f) as z:
                    rows = {k: z[k] for k in (M.BB, *KGS)}
                rows.update({s: pick[s, r][0] for s in Q.BASE})
                gb = M.Boot(turns, st.as_lists(rows), [st.S, st.S3], reps, E14.SEED_BOOT)
                pooled, _, _ = st.tables({"backbone": b, "turns": sub, "r": r}, turns, rows, {**{k: 0 for k in rows}, **{s: pick[s, r][1] for s in Q.BASE}}, gb)
                tab.append(pooled[pooled.system.isin([M.BB, *KGS, *Q.BASE])])
                ret = pooled.set_index("system")["Recall@10_retention"]
                for x in KGS:
                    for y in Q.BASE:
                        out.append(M.add_labels({"backbone": b, "turns": sub, "r": r, "contrast": f"{x} - {y}", "x": x, "y": y, "fallback_folds_y": pick[y, r][1], **gb.group_contrast(x, y), "retention_x": ret[x], "retention_y": ret[y]}, L.margin))
        print(f"{b}: {time.time() - t1:.0f} s", flush=True)
    P, C, k = pd.concat(per, ignore_index=True), pd.DataFrame(out), ["backbone", "turns", "r", "contrast"]
    want = F14[[g in set(Q.GRID[s]) for s, g in zip(F14.system, F14.strength)]]
    print("per-fold rows at the old values equal to 23.14:", M.same_values(P, want, ["backbone", "turns", "system", "strength", "fold"], ["F_n5", "covered_n5", "F_n3", *M.UT], "23.14 baselines", 1e-9))
    o = S18[[*k, "F_x_n5", "F_y_n5", "d_F_n5", "label_F", "d_Recall@10", "label_Recall"]]
    C = C.merge(o, on=k, how="left", suffixes=("", "_23_18"), validate="one_to_one")
    if not np.allclose(C.F_x_n5, C.F_x_n5_23_18, rtol=0, atol=1e-9):
        raise RuntimeError("F of the KG arms differs from 23.18")
    for m in ("label_F", "label_Recall"):
        C[f"{m}_changed"] = C[m] != C[f"{m}_23_18"]
        w = C[C.backbone == "KBRD"].pivot(index=["r", "contrast"], columns="turns", values=m)
        C = C.merge((w["all"] == w[M.NEAR]).rename(f"{m}_same_without_near_flat").reset_index().assign(backbone="KBRD"), on=["backbone", "r", "contrast"], how="left")
    files = {"kg_vs_baselines_104": C, "main_table": pd.concat(tab, ignore_index=True), "selected_settings": pd.DataFrame(sel), "all_settings_by_fold": P}
    for n, v in files.items():
        v.to_csv(a.out / f"{n}.csv", index=False)
    if a.smoke:
        print("smoke run finished, rows:", {n: len(v) for n, v in files.items()})
    else:
        (a.out / "tables.tex").write_text(E10.tex(C[C.r == M.R_PRIMARY], {"backbone": "Backbone", "turns": "Turns", "contrast": "Contrast", "d_F_n5": r"$\Delta F$", "d_F_n5_lo": "low", "d_F_n5_hi": "high", "label_F": "$F$ label",
                "d_Recall@10": r"$\Delta$R@10", "d_Recall@10_lo": "low", "d_Recall@10_hi": "high", "label_Recall": "R@10 label"}, "KG arms against baselines with 104 settings each at $r=.97$ (exploratory, unadjusted).", "tab:2321"), encoding="utf-8")
        pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 400, "display.float_format", "{:.4f}".format)
        print("\nKG ARMS AGAINST BASELINES, 104 SETTINGS EACH\n", C[[*k, "F_x_n5", "F_y_n5", "F_y_n5_23_18", "d_F_n5", "d_F_n5_lo", "d_F_n5_hi", "label_F", "d_Recall@10", "d_Recall@10_lo", "d_Recall@10_hi", "label_Recall", "label_Recall_23_18"]].to_string(index=False))
        s = files["selected_settings"]
        print("\nSELECTED SETTINGS\n", s.groupby("system")[["new_value", "outside_old_range", "at_edge", "fallback_backbone"]].sum().to_string())
    X.write_manifest(a.out, "23.21_equal_search_baselines", Path(__file__), {
        "amendment": info, "exploratory": True, "status": "secondary, unadjusted", "designed_after_seeing": ["23.17", "23.18"], "smoke": a.smoke, "labels": "new", "label_file_sha256": L.sha256, "split_scored": "validation warm + tune only",
        "heldout_loaded": False, "test_loaded": False, "grids": {s: list(g) for s, g in Q.GRID.items()}, "reps": reps, "bootstrap_seed": E14.SEED_BOOT, "F_margin": L.margin, "recall_margin": A.RECALL_MARGIN, "passes": passes,
        "lists_from_23_14": man["local_lists_sha256"], "manifest_23_18_sha256": X.sha256(E18.OUT / "experiment_manifest.json"), "kbrd_inputs_sha256": {n: X.sha256(v) for n, v in KB.KBRD_PATHS.items()}, "workers": a.workers,
        "deviations": [], "runtime_s": round(time.time() - t0, 1)})
    print(f"runtime {time.time() - t0:.0f} s, output {a.out}")
    tee.flush()


if __name__ == "__main__":
    main()
