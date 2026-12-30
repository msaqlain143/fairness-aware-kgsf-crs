#!/usr/bin/env python
"""Experiment 23.18: both controllers with KG against xQuAD-Cat, xQuAD-Pop and Global-FairCo (secondary).

Follows docs/AMENDMENT_3_RANK_MATCHED_PLACEBO.md, Section 17.3. Uses the cross-fitted lists saved by
23.14; no list is produced again. Warm + tune validation only. No held-out or test data are loaded.

Run:   .venv/Scripts/python.exe 23_18_kg_arms_vs_baselines.py
Smoke: add --smoke --out <scratch folder>   (100 replicates, checks point values only, prints no effects)
"""
from __future__ import annotations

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
from revised_faircrs import rankmatched_2317 as R
from revised_faircrs import tradeoff_2311 as T

E10 = importlib.import_module("23_10_kg_ablation_matched_utility")   # Tee, tex (unchanged)
E14 = importlib.import_module("23_14_tradeoff_movielens")            # paths, seed and systems of 23.14
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_18_kg_arms_vs_baselines"
LISTS = ROOT / "results_revised_23" / "phase_3B_local" / "experiment_23_14_lists"
BASE = (T.XC, T.XP, T.GF)
SIZE = {M.RSKG: 104, M.CFKG: 104, T.GF: 26, T.XC: 13, T.XP: 13}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    if a.smoke and a.out == OUT:
        raise ValueError("--smoke needs its own --out")
    t0, info, L, cfg = time.time(), R.amendment_info(), M.load_labels("new"), M.config("new", False)
    reps = 100 if a.smoke else cfg["reps"]
    man = json.loads((E14.OUT / "experiment_manifest.json").read_text(encoding="utf-8"))
    if man["smoke"] or man["label_file_sha256"] != L.sha256 or any(len(M.grid(s, cfg)) != n for s, n in SIZE.items()):
        raise ValueError("the 23.14 run used another configuration")
    rt = {"float_precision": "round_trip"}
    MT, SAVED = pd.read_csv(E14.OUT / "main_table.csv", **rt), pd.read_csv(E14.OUT / "baseline_contrasts.csv", **rt)
    a.out.mkdir(parents=True)
    sys.stdout = tee = E10.Tee(a.out / "console_output.log")
    print("amendment", info, "\nEXPLORATORY, secondary, unadjusted; lists of 23.14; margin:", L.margin)
    out, check = [], []
    for b in A.BACKBONES:
        st = M.Study(b, L, cfg, ("all", M.NEAR), False)
        for sub in st.sets:
            for r in M.R_ALL:
                f = LISTS / f"{b}_{sub}_r{r}.npz"
                if X.sha256(f) != man["local_lists_sha256"][f.name]:
                    raise ValueError(f"{f.name} differs from the 23.14 manifest")
                with np.load(f) as z:
                    lists = st.as_lists({k: z[k] for k in (M.BB, *M.ARMS, *BASE)})
                turns = st.turns(sub)
                if any(len(v) != len(turns) for v in lists.values()):
                    raise ValueError(f"{f.name}: other turns")
                gb = M.Boot(turns, lists, [L.S, L.S3], reps, E14.SEED_BOOT)
                q = MT[(MT.backbone == b) & (MT.turns == sub) & (MT.r == r)].set_index("system")
                for x in M.ARMS:
                    for y in BASE:
                        row = M.add_labels({"backbone": b, "turns": sub, "r": r, "contrast": f"{x} - {y}", "x": x, "y": y, "fallback_folds_x": q.fallback_folds[x], "fallback_folds_y": q.fallback_folds[y],
                                            **gb.group_contrast(x, y), "retention_x": q["Recall@10_retention"][x], "retention_y": q["Recall@10_retention"][y]}, L.margin)
                        (out if "KG" in x else check).append(row)
    C, K, k = pd.DataFrame(out), pd.DataFrame(check), ["backbone", "turns", "r", "contrast"]
    s = SAVED[SAVED.contrast.isin(K.contrast)]
    cols = ["F_x_n5", "F_y_n5", "d_F_n5", "d_Recall@10"] + ([] if a.smoke else ["d_F_n5_lo", "d_F_n5_hi", "d_Recall@10_lo", "d_Recall@10_hi", "label_F", "label_Recall"])
    print("rows without KG equal to the saved 23.14 contrasts:", M.same_values(K, s, k, cols, "23.14 baselines", 1e-9))
    # 16.7: a KBRD claim needs the same label with and without near-flat turns
    w = C[C.backbone == "KBRD"].pivot(index=["r", "contrast"], columns="turns", values=["label_F", "label_Recall"])
    same = pd.DataFrame({m: w[m]["all"] == w[m][M.NEAR] for m in ("label_F", "label_Recall")}).rename(columns=lambda c: f"{c}_same_without_near_flat").reset_index()
    C = C.merge(same.assign(backbone="KBRD"), on=["backbone", "r", "contrast"], how="left")
    C.to_csv(a.out / "kg_vs_baselines.csv", index=False)
    if a.smoke:
        print("smoke run finished, rows:", len(C))
    else:
        (a.out / "tables.tex").write_text(E10.tex(C[C.r == M.R_PRIMARY], {"backbone": "Backbone", "turns": "Turns", "contrast": "Contrast", "d_F_n5": r"$\Delta F$", "d_F_n5_lo": "low", "d_F_n5_hi": "high", "label_F": "$F$ label",
                "d_Recall@10": r"$\Delta$R@10", "d_Recall@10_lo": "low", "d_Recall@10_hi": "high", "label_Recall": "R@10 label"}, "Controllers with KG against the baselines at $r=.97$ (exploratory, unadjusted).", "tab:2318"), encoding="utf-8")
        pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 400, "display.float_format", "{:.4f}".format)
        keep = [*k, "F_x_n5", "F_y_n5", "shared_n5", "d_F_n5", "d_F_n5_lo", "d_F_n5_hi", "label_F", "d_Recall@10", "d_Recall@10_lo", "d_Recall@10_hi", "label_Recall", "fallback_folds_x", "fallback_folds_y"]
        print("\nKG ARMS AGAINST BASELINES\n", C[keep].to_string(index=False))
        print("\nKBRD LABELS WITH AND WITHOUT NEAR-FLAT TURNS\n", same.to_string(index=False))
    X.write_manifest(a.out, "23.18_kg_arms_vs_baselines", Path(__file__), {
        "amendment": info, "exploratory": True, "status": "secondary, unadjusted", "designed_after_seeing": ["23.13", "23.14", "23.13b"], "smoke": a.smoke, "labels": "new", "label_file_sha256": L.sha256,
        "split_scored": "validation warm + tune only", "heldout_loaded": False, "test_loaded": False, "reps": reps, "bootstrap_seed": E14.SEED_BOOT, "F_margin": L.margin, "recall_margin": A.RECALL_MARGIN, "settings_per_system": SIZE,
        "manifest_23_14_sha256": X.sha256(E14.OUT / "experiment_manifest.json"), "lists_from_23_14": man["local_lists_sha256"], "kbrd_inputs_sha256": {k: X.sha256(v) for k, v in KB.KBRD_PATHS.items()},
        "deviations": [], "runtime_s": round(time.time() - t0, 1)})
    print(f"runtime {time.time() - t0:.0f} s, output {a.out}")
    tee.flush()


if __name__ == "__main__":
    main()
