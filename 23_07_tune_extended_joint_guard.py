#!/usr/bin/env python
"""Experiment 23.07: final tune-only sweep with an extended lambda grid and joint utility guards.

SPLIT LOCK: only the 437 tune turns (177 conversations) are loaded and scored, with zero-initialised
ledgers, tau_q = 0, S3 n_min = 5 (secondary n_min = 3 reported). Held-out validation and the
independent test are never loaded.

Methods: Form 1 / Form 2 (alpha = 0) and Cat-FairCo (V_c-normalised), each with the K2 KG-modulated
bonus s'_i = yhat_i + lambda (w0 + (1 - w0) kappa_i) b_i over w0 in {0, .15, .25, .5, .75, 1}
(w0 = 1 is no KG) and lambda up to 128; Global-FairCo (lambda up to 64); xQuAD (category cells,
S3 3-level), per list.

Table A  joint guard: Recall@10 retention >= r AND NDCG@10 retention >= r, coverage >= 12/14.
Table B  NDCG-only guard: NDCG@10 retention >= r, coverage >= 12/14.
Stability  F_n5 over the (w0, lambda) grid for Form 1 + K2 and Form 2 + K2 at joint r = 0.97, 0.98.
Recommendation (rule fixed before looking at the result, see ROBUST_RULE): per method, among points
feasible at joint r = 0.98 (0.97 if none) with lambda strictly inside the grid, minimise the worst
F_n5 over the point and its grid neighbours (adjacent lambda at the same w0, adjacent w0 at the
same lambda), every one of which must be feasible at joint r - 0.01. Ties go to higher NDCG@10.

Run: .venv/Scripts/python.exe 23_07_tune_extended_joint_guard.py
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from revised_faircrs import diagnostics as Dg
from revised_faircrs import diagnostics_2306 as D6
from revised_faircrs import experiment as X
from revised_faircrs import rerank

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_07_tune_final"
LAMS = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0]
LAMS_GLOBAL = [l for l in LAMS if l <= 64.0]
W0S = [0.0, 0.15, 0.25, 0.5, 0.75, 1.0]
GAMMAS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
TARGETS = [0.99, 0.98, 0.97, 0.95]
SEL_R, SEL_R_FALLBACK, SLACK = 0.98, 0.97, 0.01
ROBUST_RULE = ("feasible at joint r (0.98, else 0.97), lambda/gamma strictly interior to the grid; "
               "minimise worst F_n5 over the point and its grid neighbours (adjacent lambda at same w0, "
               "adjacent w0 at same lambda), all feasible at joint r - 0.01; ties -> higher NDCG@10")
EPS = 1e-12


def feasible(df, r, guard, cov0):
    ok = df.coverage_n5 >= cov0 - EPS
    if guard in ("joint", "recall"):
        ok &= df.recall_retention >= r - EPS
    if guard in ("joint", "ndcg"):
        ok &= df.ndcg_retention >= r - EPS
    return ok


def frontier(points, group_cols, guard, cov0, grid_max):
    rows = []
    for key, g in points.groupby(group_cols, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        for r in TARGETS:
            base = dict(zip(group_cols, key), guard=guard, target=r)
            f = g[feasible(g, r, guard, cov0)]
            if f.empty:
                rows.append({**base, "feasible": False})
                continue
            b = f.sort_values(["F_n5", "NDCG@10"], ascending=[True, False]).iloc[0]
            rows.append({**base, "feasible": True, "lam_at_grid_edge": bool(b.lam >= grid_max[b.method] - EPS),
                         "full_coverage_14": bool(b.coverage_n5 >= 1 - EPS),
                         **b.drop(labels=[c for c in group_cols if c in b.index]).to_dict()})
    return pd.DataFrame(rows)


def recommend(g, grid, w_grid, cov0):
    """Robust interior operating point for one method (see ROBUST_RULE)."""
    g = g.set_index(["w0", "lam"])
    for r in (SEL_R, SEL_R_FALLBACK):
        ok_r = feasible(g, r, "joint", cov0)
        ok_s = feasible(g, r - SLACK, "joint", cov0)
        best = None
        for (w0, lam), row in g[ok_r].iterrows():
            li = grid.index(lam)
            if li == 0 or li == len(grid) - 1:
                continue
            nb = [(w0, grid[li - 1]), (w0, grid[li + 1])]
            if len(w_grid) > 1:
                wi = w_grid.index(w0)
                nb += [(w_grid[j], lam) for j in (wi - 1, wi + 1) if 0 <= j < len(w_grid)]
            nb = [k for k in nb if k in g.index]
            if not all(ok_s.loc[k] for k in nb):
                continue
            worst = max([row.F_n5] + [g.loc[k].F_n5 for k in nb])
            cand = (worst, -row["NDCG@10"], w0, lam, r, len(nb))
            if best is None or cand[:2] < best[:2]:
                best = cand
        if best is not None:
            worst, _, w0, lam, r, nnb = best
            return {"selected_at_joint_r": r, "w0": w0, "lam": lam, "robust_worst_F_n5": worst,
                    "n_neighbours": nnb, **g.loc[(w0, lam)].to_dict()}
    return {"selected_at_joint_r": np.nan}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    t0 = time.time()
    ctx = Dg.TuneContext()
    S, G = ctx.S, ctx.G
    cov0 = ctx.base["tune"]["coverage_n5"]
    assert len(ctx.turns) == 437 and len({t.conv for t in ctx.turns}) == 177

    inner = {"Form1": lambda l: rerank.DeficitController(S, "form1", 0.0, l),
             "Form2": lambda l: rerank.DeficitController(S, "form2", 0.0, l),
             "Cat_FairCo": lambda l: rerank.FairCoController(S, l, "Vc")}

    def factory(f, lam, w0):
        return (lambda: Dg.KGModulated(f(lam), w0)) if w0 != 1.0 else (lambda: f(lam))

    pts = []
    for name, f in inner.items():
        for w0 in W0S:
            for lam in LAMS:
                ev = ctx.run("tune", factory(f, lam, w0), 0.0, "R0", "zero")
                pts.append({"method": name, "w0": w0, "lam": lam, **X.flat(ev)})
    for lam in LAMS_GLOBAL:
        ev = ctx.run("tune", lambda l=lam: rerank.FairCoController(G, l, "Vc"), 0.0, "R0", "zero")
        pts.append({"method": "Global_FairCo", "w0": 1.0, "lam": lam, **X.flat(ev)})
    for v in ("category_cells", "S3_3level"):
        for gm in GAMMAS:
            ev = D6.run_xquad(ctx, v, gm)
            pts.append({"method": f"xQuAD_{v}", "w0": 1.0, "lam": gm, **X.flat(ev)})
    P = pd.DataFrame(pts)
    P["kg"] = np.where(P.w0 < 1.0, "K2", "noKG")
    P["variant"] = P.method + np.where(P.w0 < 1.0, "+K2", "")
    grid_max = {m: max(LAMS) for m in inner} | {"Global_FairCo": max(LAMS_GLOBAL)} | \
               {f"xQuAD_{v}": max(GAMMAS) for v in ("category_cells", "S3_3level")}

    A = frontier(P, ["variant", "method"], "joint", cov0, grid_max)
    sixB = P[P.method.isin(inner)]
    B = frontier(sixB, ["variant", "method"], "ndcg", cov0, grid_max)

    # stability grids (Form 1 + K2, Form 2 + K2; no-KG column included for reference)
    stab = []
    for meth in ("Form1", "Form2"):
        g = P[P.method == meth]
        for r in (0.97, 0.98):
            ok = feasible(g, r, "joint", cov0)
            gg = g.assign(F_feasible=np.where(ok, g.F_n5, np.nan), joint_r=r)
            stab.append(gg[["method", "joint_r", "w0", "lam", "F_feasible", "F_n5", "recall_retention",
                            "ndcg_retention", "coverage_n5"]])
    stab = pd.concat(stab, ignore_index=True)

    # recommendations
    recs = []
    for var, g in P.groupby("variant", sort=False):
        meth = g.method.iloc[0]
        grid = GAMMAS if meth.startswith("xQuAD") else (LAMS_GLOBAL if meth == "Global_FairCo" else LAMS)
        wg = [w for w in W0S if w < 1.0] if var.endswith("+K2") else [1.0]
        recs.append({"variant": var, **recommend(g.drop(columns=["kg", "variant", "method"]), grid, wg, cov0)})
    R = pd.DataFrame(recs)

    a.out.mkdir(parents=True)
    P.to_csv(a.out / "points.csv", index=False)
    A.to_csv(a.out / "tableA_joint_guard_frontier.csv", index=False)
    B.to_csv(a.out / "tableB_ndcg_matched_frontier.csv", index=False)
    stab.to_csv(a.out / "stability_grid.csv", index=False)
    R.to_csv(a.out / "recommended_operating_points.csv", index=False)
    X.write_manifest(a.out, "23.07_tune_extended_joint_guard", Path(__file__), {
        "split_scored": "tune only", "heldout_loaded": False, "test_loaded": False, "test_split_accessed": False,
        "tune_turns": len(ctx.turns), "tune_conversations": len({t.conv for t in ctx.turns}), "ledger_init": "zero",
        "tau_q": 0.0, "A0_tune": {k: ctx.base["tune"][k] for k in ("Recall@10", "NDCG@10", "MRR@10", "F_n5", "F_n3", "coverage_n5")},
        "coverage_floor": cov0, "lambda_grid": LAMS, "lambda_grid_global": LAMS_GLOBAL, "w0_grid": W0S,
        "gamma_grid": GAMMAS, "targets": TARGETS, "form_alpha": 0.0, "recommendation_rule": ROBUST_RULE,
        "recommendations_are_not_frozen": True, "runtime_s": round(time.time() - t0, 1)})

    pd.set_option("display.width", 300, "display.max_columns", 60, "display.max_rows", 1000,
                  "display.float_format", "{:.4f}".format)
    cols = ["w0", "lam", "F_n5", "F_n3", "recall_retention", "ndcg_retention", "mrr_retention", "coverage_n5",
            "zero_exposure_cells_n5", "mean_theta_min_n5", "mean_gini_n5", "lam_at_grid_edge", "full_coverage_14"]
    print("A0 tune:", {k: round(ctx.base['tune'][k], 4) for k in ("Recall@10", "NDCG@10", "MRR@10", "F_n5", "F_n3", "coverage_n5")})
    print("\nTABLE A joint\n", A[["variant", "target", "feasible"] + cols].to_string(index=False))
    print("\nTABLE B ndcg\n", B[["variant", "target", "feasible"] + cols].to_string(index=False))
    for meth in ("Form1", "Form2"):
        for r in (0.97, 0.98):
            s = stab[(stab.method == meth) & (stab.joint_r == r)]
            print(f"\nSTABILITY {meth} joint r={r} (F_n5, NaN = infeasible)\n",
                  s.pivot(index="w0", columns="lam", values="F_feasible").to_string())
    print("\nRECOMMENDED\n", R[["variant", "selected_at_joint_r", "w0", "lam", "robust_worst_F_n5", "n_neighbours",
                               "F_n5", "F_n3", "recall_retention", "ndcg_retention", "mrr_retention", "coverage_n5",
                               "zero_exposure_cells_n5", "mean_theta_min_n5", "mean_gini_n5"]].to_string(index=False))
    print(f"\nruntime {time.time() - t0:.0f}s Output: {a.out}")


if __name__ == "__main__":
    main()
