#!/usr/bin/env python
"""Experiment 23.05: tune-split-only diagnostics before any configuration is frozen.

TUNE LOCK: only the 437 tune turns (177 conversations) are loaded and scored, with
zero-initialised ledgers. Held-out validation and the independent test are never loaded.

Check 1  matched-utility Pareto frontier at tau_q = 0 (ungated), dense lambda sweep:
         Form 2 (chi^2 descent), Form 1 (ratio), Cat-FairCo (max(0, m - e), V_c-normalised),
         Global-FairCo (Morik et al. on global S3 levels). Each is run with and without
         within-group inverse-exposure spreading (bonus / (1 + x_i^pre)). Methods are matched
         at Recall@10 retention >= {0.99, 0.98, 0.97, 0.95} with coverage >= A0's 12/14.
Check 2  KG value: K1 binding gate (tau_q in {0.002, 0.005, 0.01, 0.015}; KG q vs softmax q vs
         no gate), K2 KG-modulated bonus (w0 in {0, 0.25, 0.5} vs w0 = 1, no KG) and K3 KG-rank
         precision for tail targets vs non-target tail candidates, stratified by KGSF rank band.
Check 3  non-degenerate joint Steck calibration: q over 36 cells plus an 'other' bucket
         (A0's other share), weighted by A0 category demand or uniformly; KL(q || p~), eps = 0.01.
Form 1 and Form 2 use alpha = 0, as both F2 selections did.

Run: .venv/Scripts/python.exe 23_05_tune_pareto_and_kg_diagnostic.py
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from revised_faircrs import diagnostics as Dg
from revised_faircrs import experiment as X
from revised_faircrs import rerank

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_05_diag"
LAMS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0]
TARGETS = [0.99, 0.98, 0.97, 0.95]
K1_TAUS = [0.002, 0.005, 0.01, 0.015]
K_LAMS = [1.0, 2.0, 4.0, 8.0]
W0S = [0.0, 0.25, 0.5, 1.0]
GAMMAS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    t0 = time.time()
    ctx = Dg.TuneContext()
    S, G, n_items = ctx.S, ctx.G, len(ctx.catalog)
    cov0 = ctx.base["tune"]["coverage_n5"]
    assert len(ctx.turns) == 437 and len({t.conv for t in ctx.turns}) == 177

    methods = {
        "Form2_chi2": lambda lam: rerank.DeficitController(S, "form2", 0.0, lam),
        "Form1_ratio": lambda lam: rerank.DeficitController(S, "form1", 0.0, lam),
        "Cat_FairCo": lambda lam: rerank.FairCoController(S, lam, "Vc"),
        "Global_FairCo": lambda lam: rerank.FairCoController(G, lam, "Vc"),
    }

    # ---------------- Check 1
    pts = []
    for name, fac in methods.items():
        for spread in (False, True):
            for lam in LAMS:
                mk = (lambda f=fac, l=lam, s=spread: Dg.SpreadWrapper(f(l), n_items) if s else f(l))
                ev = ctx.run("tune", mk, 0.0, "R0", "zero")
                pts.append({"method": name, "spread": spread, "lam": lam, **X.flat(ev)})
    c1 = pd.DataFrame(pts)
    c1m = Dg.matched(c1, ["method", "spread"], TARGETS, cov0)

    # ---------------- Check 2: K1 binding gate (Form 2)
    k1 = []
    for lam in K_LAMS:
        ev = ctx.run("tune", lambda l=lam: rerank.DeficitController(S, "form2", 0.0, l), 0.0, "R0", "zero")
        k1.append({"design": "K1", "variant": "no_gate", "tau_q": 0.0, "lam": lam, **X.flat(ev)})
        for tau in K1_TAUS:
            for qk, lab in (("R0", "with_KG"), ("soft", "no_KG")):
                ev = ctx.run("tune", lambda l=lam: rerank.DeficitController(S, "form2", 0.0, l), tau, qk, "zero")
                k1.append({"design": "K1", "variant": lab, "tau_q": tau, "lam": lam, **X.flat(ev)})
    k1 = pd.DataFrame(k1)
    # ---------------- K2 KG-modulated bonus (all candidates eligible)
    k2 = []
    for lam in K_LAMS:
        for w0 in W0S:
            mk = (lambda l=lam, w=w0: Dg.KGModulated(rerank.DeficitController(S, "form2", 0.0, l), w))
            ev = ctx.run("tune", mk, 0.0, "R0", "zero")
            k2.append({"design": "K2", "variant": "no_KG(w0=1)" if w0 == 1.0 else f"KG_w0={w0}", "w0": w0,
                       "lam": lam, **X.flat(ev)})
    k2 = pd.DataFrame(k2)
    kmatch = pd.concat([Dg.matched(k1, ["variant"], TARGETS, cov0).assign(design="K1"),
                        Dg.matched(k2, ["variant"], TARGETS, cov0).assign(design="K2")], ignore_index=True)
    # ---------------- K3 KG precision for tail targets
    bands = [(1, 10), (11, 50), (51, 100), (101, 500)]
    rec = []
    for t in ctx.turns:
        lv = S.level[t.rows]
        tg = set(t.targets)
        is_t = np.array([int(i) in tg for i in t.ids])
        for p, (lo, hi) in ((p, b) for p in (0, 1, 2) for b in bands):
            sl = slice(lo - 1, hi)
            m = lv[sl] == p
            kg = t.kg_rank[sl] > 0
            it = is_t[sl]
            rec.append({"level": p, "band": f"{lo}-{hi}", "targets": int((m & it).sum()),
                        "targets_kg": int((m & it & kg).sum()), "nontargets": int((m & ~it).sum()),
                        "nontargets_kg": int((m & ~it & kg).sum())})
    k3 = pd.DataFrame(rec).groupby(["level", "band"], sort=False).sum().reset_index()
    tot = pd.DataFrame(rec).groupby("level").sum(numeric_only=True).reset_index().assign(band="all 1-500")
    k3 = pd.concat([k3, tot], ignore_index=True)
    k3["level_label"] = k3.level.map({0: "L1 {0-1}", 1: "L2 {2-5}", 2: "L3 {>=6}"})
    k3["P_kg_given_target"] = k3.targets_kg / k3.targets.replace(0, np.nan)
    k3["P_kg_given_nontarget"] = k3.nontargets_kg / k3.nontargets.replace(0, np.nan)
    k3["kg_lift"] = k3.P_kg_given_target / k3.P_kg_given_nontarget
    k3["P_target_given_kg"] = k3.targets_kg / (k3.targets_kg + k3.nontargets_kg).replace(0, np.nan)
    k3["P_target_given_nokg"] = (k3.targets - k3.targets_kg) / ((k3.targets - k3.targets_kg)
                                                                + (k3.nontargets - k3.nontargets_kg)).replace(0, np.nan)
    pairs = sum(len(t.targets) for t in ctx.turns)
    in_pool = sum(int(tg in set(map(int, t.ids))) for t in ctx.turns for tg in t.targets)

    # ---------------- Check 3: joint Steck
    c3, targets_info = [], {}
    for wt in ("demand", "uniform"):
        q, info = Dg.joint_target(S, ctx.base["tune"]["_lists"], wt)
        targets_info[wt] = info
        for gm in GAMMAS:
            ev = Dg.run_steck_joint(ctx, q, gm)
            c3.append({"weighting": wt, "gamma": gm, **X.flat(ev)})
    c3 = pd.DataFrame(c3)

    # ---------------- write
    a.out.mkdir(parents=True)
    c1.to_csv(a.out / "check1_points.csv", index=False)
    c1m.to_csv(a.out / "check1_matched_frontier.csv", index=False)
    k1.to_csv(a.out / "check2_K1_binding_gate.csv", index=False)
    k2.to_csv(a.out / "check2_K2_kg_modulated_bonus.csv", index=False)
    kmatch.to_csv(a.out / "check2_matched_frontier.csv", index=False)
    k3.to_csv(a.out / "check2_K3_tail_kg_precision.csv", index=False)
    c3.to_csv(a.out / "check3_steck_joint.csv", index=False)
    X.write_manifest(a.out, "23.05_tune_pareto_and_kg_diagnostic", Path(__file__), {
        "split_scored": "tune only", "heldout_loaded": False, "test_loaded": False,
        "tune_turns": len(ctx.turns), "tune_conversations": len({t.conv for t in ctx.turns}),
        "tune_pairs": pairs, "tune_targets_in_top500": in_pool, "ledger_init": "zero",
        "A0_tune": {k: ctx.base["tune"][k] for k in ("Recall@10", "NDCG@10", "F_n5", "F_n3", "coverage_n5")},
        "coverage_floor": cov0, "lambda_grid": LAMS, "retention_targets": TARGETS,
        "form_alpha": 0.0, "steck_eps": 0.01, "steck_targets": targets_info,
        "matching": "step frontier: min F_n5 among points with recall retention >= target and coverage >= floor",
        "runtime_s": round(time.time() - t0, 1)})

    pd.set_option("display.width", 260, "display.max_columns", 40, "display.float_format", "{:.4f}".format)
    cols = ["lam", "recall_retention", "Recall@10", "NDCG@10", "F_n5", "F_n3", "mean_theta_min_n5",
            "zero_exposure_cells_n5", "coverage_n5", "mean_gini_n5"]
    print("A0 tune:", {k: round(ctx.base['tune'][k], 4) for k in ("Recall@10", "NDCG@10", "F_n5", "F_n3", "coverage_n5", "mean_gini_n5")})
    print("\nCHECK 1 matched\n", c1m[["method", "spread", "target_recall_retention", "feasible"] + cols].to_string(index=False))
    print("\nCHECK 2 matched\n", kmatch[["design", "variant", "target_recall_retention", "feasible"] + cols].to_string(index=False))
    print("\nK1 raw\n", k1[["variant", "tau_q"] + cols + ["mean_eligible", "fallback_turn_rate"]].to_string(index=False))
    print("\nK2 raw\n", k2[["variant"] + cols].to_string(index=False))
    print("\nK3\n", k3.to_string(index=False), f"\npairs={pairs} targets_in_top500={in_pool}")
    print("\nCHECK 3\n", targets_info, "\n", c3[["weighting", "gamma"] + cols[1:]].to_string(index=False))
    print(f"\nruntime {time.time() - t0:.0f}s Output: {a.out}")


if __name__ == "__main__":
    main()
