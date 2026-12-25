#!/usr/bin/env python
"""Experiment 23.09b: pre-declared common-budget KBRD held-out confirmation.

Second, declared look at KBRD held-out, made to fix the unequal-budget selection in 23.09 (where
Form 1 + K2 was picked at joint r = 0.98 but its comparators at r = 0.97). Every method now uses the
same tune budget: the 23.07 robust neighbourhood rule at joint Recall@10 AND NDCG@10 retention
>= 0.97 with coverage >= A0's tune coverage. Picks come from 23.09's saved tune CSV (read-only):
  Form 1 + K2 (w0 .25, lambda 16), Form 1 no KG (lambda 3), Cat-FairCo (lambda 12) - asserted;
  xQuAD-Cat - robust r = 0.97 winner from the CSV;
  Global-FairCo - infeasible at 0.97, so its best feasible tune point (min F_n5 at joint r = 0.95),
  explicitly marked as a fallback;
  Cat-FairCo + K2 - not swept in 23.09, so swept here on TUNE ONLY with 23.09's exact lambda and w0
  grids and selected by the same rule before any held-out list is built.
No parameter is chosen on held-out. No flat-score handling is added.

TEST-SPLIT LOCK: no test split of either backbone is read (data.guard refuses results_final_test_m2).

Run: .venv/Scripts/python.exe 23_09b_kbrd_common_budget_heldout.py
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from revised_faircrs import diagnostics as Dg
from revised_faircrs import experiment as X
from revised_faircrs import heldout_2308 as H
from revised_faircrs import kbrd_2309 as KB
from revised_faircrs import rerank

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_09b_kbrd_common_budget"
TUNE_CSV = ROOT / "results_revised_23" / "experiment_23_09_kbrd_val" / "step2b_tune_points.csv"
LAMS = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0, 256.0, 384.0, 512.0]
W0_K2 = [0.0, 0.15, 0.25, 0.5, 0.75]
GAMMAS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
R_COMMON, R_GLOBAL_FALLBACK = 0.97, 0.95
REPS, SEED = 2000, 23092
DECLARED = {"KBRD-KG-FairCRS": ("Form1+K2", 0.25, 16.0), "KBRD-NoKG": ("Form1", 1.0, 3.0),
            "KBRD-Cat-FairCo": ("Cat_FairCo", 1.0, 12.0)}


def factory(S, kind, lam, w0):
    base = (lambda: rerank.DeficitController(S, "form1", 0.0, lam)) if kind == "form1" else \
           (lambda: rerank.FairCoController(S, lam, "Vc"))
    return (lambda: Dg.KGModulated(base(), w0)) if w0 != 1.0 else base


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    t0 = time.time()
    ctx = KB.KbrdContext()
    S, G = ctx.S, ctx.G
    cov0 = ctx.base["tune"]["coverage_n5"]
    P = pd.read_csv(TUNE_CSV)

    # ---------------- selection on tune only (before any held-out list is built)
    picks = {}
    for lab, (m, w0, lam) in DECLARED.items():
        g = P[P.method == m].drop(columns=["method"])
        wg = W0_K2 if m == "Form1+K2" else [1.0]
        rp = KB.robust_pick(g, LAMS, wg, cov0, rs=(R_COMMON,))
        assert rp is not None and (rp["w0"], rp["lam"]) == (w0, lam), (lab, rp and (rp["w0"], rp["lam"]))
        picks[lab] = {"method": m, "rule": f"robust joint r={R_COMMON}", "source": "23.09 tune CSV", **rp}
    g = P[P.method == "xQuAD_Cat"].drop(columns=["method"])
    rp = KB.robust_pick(g, GAMMAS, [1.0], cov0, rs=(R_COMMON,))
    picks["KBRD-xQuAD-Cat"] = {"method": "xQuAD_Cat", "rule": f"robust joint r={R_COMMON}", "source": "23.09 tune CSV", **rp}
    g = P[P.method == "Global_FairCo"].drop(columns=["method"])
    assert KB.robust_pick(g, LAMS, [1.0], cov0, rs=(R_COMMON,)) is None and KB.frontier_pick(g, R_COMMON, cov0) is None
    fp = KB.frontier_pick(g, R_GLOBAL_FALLBACK, cov0)
    picks["KBRD-Global-FairCo"] = {"method": "Global_FairCo", "rule": f"FALLBACK: infeasible at {R_COMMON}; min F_n5 at joint r={R_GLOBAL_FALLBACK}",
                                   "source": "23.09 tune CSV", "selected_at_joint_r": R_GLOBAL_FALLBACK, **fp.to_dict()}
    ck = []
    for w0 in W0_K2:
        for lam in LAMS:
            ev = ctx.run("tune", factory(S, "fairco", lam, w0), 0.0, "R0", "zero")
            ck.append({"method": "Cat_FairCo+K2", "w0": w0, "lam": lam, **X.flat(ev)})
    CK = pd.DataFrame(ck)
    rp = KB.robust_pick(CK.drop(columns=["method"]), LAMS, W0_K2, cov0, rs=(R_COMMON,))
    picks["KBRD-Cat-FairCo+K2"] = ({"method": "Cat_FairCo+K2", "rule": f"robust joint r={R_COMMON}",
                                    "source": "tune-only sweep in 23.09b (23.09 grids)", **rp} if rp else
                                   {"method": "Cat_FairCo+K2", "rule": "infeasible", "source": "tune-only sweep in 23.09b"})
    SEL = pd.DataFrame([{"system": k, **v} for k, v in picks.items()])

    # ---------------- held-out, once
    bh = ctx.base["heldout"]
    evs = {"A0": {**bh, "recall_retention": 1.0, "ndcg_retention": 1.0, "mrr_retention": 1.0,
                  "reduction_pct_n5": 0.0, "reduction_pct_n3": 0.0}}
    for lab in ("KBRD-KG-FairCRS", "KBRD-NoKG", "KBRD-Cat-FairCo", "KBRD-Cat-FairCo+K2", "KBRD-xQuAD-Cat", "KBRD-Global-FairCo"):
        p = picks[lab]
        if "lam" not in p:
            continue
        if p["method"] == "xQuAD_Cat":
            evs[lab] = H.run_xquad(ctx, "heldout", "category_cells", p["lam"])
        else:
            SS = G if p["method"] == "Global_FairCo" else S
            kind = "form1" if p["method"].startswith("Form1") else "fairco"
            evs[lab] = ctx.run("heldout", factory(SS, kind, p["lam"], p["w0"]), 0.0, "R0", "zero")
    cols = ["Recall@10", "recall_retention", "NDCG@10", "ndcg_retention", "MRR@10", "mrr_retention",
            "F_n5", "reduction_pct_n5", "F_n3", "reduction_pct_n3", "C_L_plus_n5", "coverage_n5",
            "zero_exposure_cells_n5", "mean_theta_min_n5", "worst_theta_min_n5", "mean_gini_n5",
            "coverage_n3", "zero_exposure_cells_n3", "mean_theta_min_n3", "mean_gini_n3"]
    MAIN = pd.DataFrame([{"system": k, **{c: X.flat(v).get(c, np.nan) for c in cols}} for k, v in evs.items()])
    pb = H.PairedBootstrap(ctx.split["heldout"], {k: v["_lists"] for k, v in evs.items()}, [S, ctx.S3], REPS, SEED)
    pairs = [("KBRD-KG-FairCRS", "A0"), ("KBRD-KG-FairCRS", "KBRD-NoKG"), ("KBRD-KG-FairCRS", "KBRD-Cat-FairCo"),
             ("KBRD-NoKG", "KBRD-Cat-FairCo"), ("KBRD-KG-FairCRS", "KBRD-xQuAD-Cat")]
    CON = pd.DataFrame([pb.contrast(x, y) for x, y in pairs])
    wl = []
    for name in [k for k in evs if k != "A0"]:
        for tag in ("n5", "n3"):
            t1, t0_ = evs[name][f"terms_{tag}"], bh[f"terms_{tag}"]
            for c in sorted(t1):
                if t1[c]["in_C_L_plus"] and t0_[c]["in_C_L_plus"]:
                    wl.append({"system": name, "structure": tag, "category": c, "D_c": t1[c]["D_c"], "D_c_A0": t0_[c]["D_c"],
                               "result": "win" if t1[c]["D_c"] < t0_[c]["D_c"] else
                               ("tie" if t1[c]["D_c"] == t0_[c]["D_c"] else "REGRESSION")})
    WL = pd.DataFrame(wl)

    a.out.mkdir(parents=True)
    SEL.to_csv(a.out / "locked_common_budget_picks.csv", index=False)
    CK.to_csv(a.out / "tune_only_cat_fairco_k2_sweep.csv", index=False)
    MAIN.to_csv(a.out / "heldout_main_table.csv", index=False)
    CON.to_csv(a.out / "heldout_paired_contrasts.csv", index=False)
    WL.to_csv(a.out / "heldout_per_category_vs_A0.csv", index=False)
    X.write_manifest(a.out, "23.09b_kbrd_common_budget_heldout", Path(__file__), {
        "backbone": "KBRD", "second_declared_heldout_look": True, "reason": "fix unequal-budget selection in 23_09",
        "test_loaded": False, "kbrd_test_accessed": False, "kgsf_test_accessed": False,
        "parameters_tuned_on_heldout": False, "flat_score_handling_added": False,
        "common_budget": {"rule": "23.07 robust neighbourhood rule", "joint_retention_r": R_COMMON, "coverage_floor_tune": cov0},
        "global_fairco_fallback_r": R_GLOBAL_FALLBACK,
        "cat_fairco_k2_note": "not swept in 23.09; swept here on tune only with 23.09 grids, selected before held-out",
        "tune_points_source": str(TUNE_CSV.relative_to(ROOT)).replace("\\", "/"), "tune_points_sha256": X.sha256(TUNE_CSV),
        "kbrd_inputs_sha256": {k: X.sha256(v) for k, v in KB.KBRD_PATHS.items()},
        "locked": {k: {kk: v.get(kk) for kk in ("method", "rule", "w0", "lam", "selected_at_joint_r")} for k, v in picks.items()},
        "heldout_turns": len(ctx.split["heldout"]), "heldout_conversations": len({t.conv for t in ctx.split["heldout"]}),
        "heldout_events": sum(len(t.event_ids) for t in ctx.split["heldout"]), "ledger_init": "zero", "tau_q": 0.0,
        "bootstrap": {"reps": REPS, "seed": SEED, "unit": "conversation", "paired": True},
        "runtime_s": round(time.time() - t0, 1)})

    pd.set_option("display.width", 320, "display.max_columns", 60, "display.max_rows", 500,
                  "display.float_format", "{:.4f}".format)
    print("A0 tune coverage floor", cov0)
    print("\nPICKS\n", SEL[["system", "rule", "source", "selected_at_joint_r", "w0", "lam", "F_n5", "recall_retention",
                           "ndcg_retention", "coverage_n5"]].to_string(index=False))
    print("\nMAIN\n", MAIN.to_string(index=False))
    print("\nCONTRASTS\n", CON.to_string(index=False))
    for name in [k for k in evs if k != "A0"]:
        for tag in ("n5", "n3"):
            s = WL[(WL.system == name) & (WL.structure == tag)]
            reg = s[s.result == "REGRESSION"].category.tolist()
            print(f"WINLOSS {name} {tag}: wins {int((s.result == 'win').sum())}/{len(s)} regressions {len(reg)} {reg}")
    print(f"\nruntime {time.time() - t0:.0f}s Output: {a.out}")


if __name__ == "__main__":
    main()
