#!/usr/bin/env python
"""Check 23.13b: is kappa related to the backbone rank? (UNPLANNED, descriptive, inputs only)

First run ad hoc on 2026-12-29, after the 23.13 results were known; saved as a script on 2026-12-30.
It is in no protocol or amendment and enters no decision rule. No list is reranked and no F is
computed. Same calculation as the ad hoc run: warm + tune validation turns, MovieLens labels,
candidates in at least one comparable cell. No held-out or test data are loaded.

Spearman correlation per turn between kappa and the backbone rank with its sign reversed, so that a
positive value means: better-ranked candidates have higher kappa. Turns with fewer than 5 candidates
with kappa > 0 are left out. Turn values are averaged without weights.

Run: .venv/Scripts/python.exe 23_13b_kappa_rank_check.py
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from revised_faircrs import ablation_2310 as A
from revised_faircrs import experiment as X
from revised_faircrs import kbrd_2309 as KB
from revised_faircrs import movielens_2313 as M

E10 = importlib.import_module("23_10_kg_ablation_matched_utility")   # Tee (unchanged)
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_13b_kappa_rank_check"
AD_HOC = {"KGSF": (1417, .107, 218, 260, .275, 254, 278), "KBRD": (1419, .118, 208, 259, .264, 253, 282)}   # printed on 2026-12-29
COLS = ["turns", "spearman_kappa_rank", "median_rank_kappa_pos", "median_rank_kappa_zero", "share_kappa_pos",
        "within_level_median_rank_kappa_pos", "within_level_median_rank_all"]


def check(backbone: str, L) -> dict:
    corr, med, share, lev = [], [], [], []
    for t in A.load_turns(backbone, L.S):
        c, k, rk = A.comparable(L.S, t.rows), t.kappa, np.arange(len(t.kappa)) + 1
        if (k[c] > 0).sum() < 5:
            continue
        corr.append(pd.Series(k[c]).corr(pd.Series(-rk[c]), method="spearman"))
        med.append((np.median(rk[c & (k > 0)]), np.median(rk[c & (k == 0)])))
        share.append((k[c] > 0).mean())
        for p in range(3):
            m = c & (L.S.level[t.rows] == p)
            if (k[m] > 0).sum() >= 2:
                lev.append((np.median(rk[m & (k > 0)]), np.median(rk[m])))
    return dict(zip(COLS, (len(corr), np.nanmean(corr), *np.mean(med, axis=0), np.mean(share), *np.mean(lev, axis=0))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    L, rows = M.load_labels("new"), []
    for b in A.BACKBONES:
        r = check(b, L)
        got = (r["turns"], round(r["spearman_kappa_rank"], 3), *(round(r[c]) for c in COLS[2:4]), round(r["share_kappa_pos"], 3), *(round(r[c]) for c in COLS[5:]))
        if got != AD_HOC[b]:
            raise RuntimeError(f"{b}: {got} differs from the ad hoc run {AD_HOC[b]}")
        rows.append({"backbone": b, **r})
    a.out.mkdir(parents=True)
    sys.stdout = tee = E10.Tee(a.out / "console_output.log")
    d = pd.DataFrame(rows)
    d.to_csv(a.out / "kappa_rank_check.csv", index=False)
    print("UNPLANNED descriptive check, inputs only; equal to the ad hoc run of 2026-12-29\n", d.round(3).to_string(index=False))
    X.write_manifest(a.out, "23.13b_kappa_rank_check", Path(__file__), {
        "unplanned": True, "first_run": "ad hoc, 2026-12-29, after the 23.13 results", "status": "descriptive, no decision rule", "labels": "new", "label_file_sha256": L.sha256,
        "split_scored": "none (inputs of validation warm + tune only)", "heldout_loaded": False, "test_loaded": False,
        "kbrd_inputs_sha256": {k: X.sha256(v) for k, v in KB.KBRD_PATHS.items()}})
    tee.flush()


if __name__ == "__main__":
    main()
