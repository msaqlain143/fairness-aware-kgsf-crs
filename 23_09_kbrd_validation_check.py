#!/usr/bin/env python
"""Experiment 23.09: validation-only cross-backbone check of KG-FairCRS on KBRD.

Step 1  audit of the frozen KBRD validation exports (22.04B), event/turn/split alignment with KGSF,
        KBRD score scale, and KG evidence (R0_filtered retrieval lists from 22.35B, looked up per
        KBRD candidate; the retrieval is context-only, so no retrieval is re-run).
Step 2a S3 (n_min = 5) reachability in KBRD vs KGSF Top-500 pools and K3 tail-target KG precision
        on warm + tune.
Step 2b tune-only lambda sweeps (zero-initialised ledgers, tau_q = 0, alpha = 0) and selection by the
        23.07 rules: robust neighbourhood rule (primary) and the joint r = 0.98 frontier point (Bal).
Step 2c one evaluation of the selected configurations on KBRD held-out, with a paired
        conversation-cluster bootstrap (2000 replicates, seed 2309).

TEST-SPLIT LOCK: no test split of either backbone is read (data.guard refuses results_final_test_m2).

Run: .venv/Scripts/python.exe 23_09_kbrd_validation_check.py
"""
from __future__ import annotations

import argparse
import importlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from revised_faircrs import data
from revised_faircrs import diagnostics as Dg
from revised_faircrs import diagnostics_2306 as D6
from revised_faircrs import experiment as X
from revised_faircrs import heldout_2308 as H
from revised_faircrs import kbrd_2309 as KB
from revised_faircrs import rerank

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_09_kbrd_val"
K3 = importlib.import_module("23_06_tune_k2_and_xquad")  # same K3 counting/statistics as 23.06

LAMS = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0, 256.0, 384.0, 512.0]
W0S = [0.0, 0.15, 0.25, 0.5, 0.75, 1.0]
GAMMAS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
REPS, SEED = 2000, 2309


def factory(S, kind, lam, w0):
    base = (lambda: rerank.DeficitController(S, "form1", 0.0, lam)) if kind == "form1" else \
           (lambda: rerank.FairCoController(S, lam, "Vc"))
    return (lambda: Dg.KGModulated(base(), w0)) if w0 != 1.0 else base


def reachability(turns, S, label):
    seen = set()
    for t in turns:
        seen.update(map(int, t.rows))
    rows = []
    for k, (c, p) in enumerate(S.cells):
        mem = S.members[k]
        rows.append({"backbone": label, "category": c, "level": p, "M_cp": len(mem),
                     "in_pool": int(sum(int(m) in seen for m in mem))})
    df = pd.DataFrame(rows)
    per_turn = {p: float(np.mean([np.sum(S.level[t.rows] == p) for t in turns])) for p in (0, 1, 2)}
    lv = df.groupby("level")[["M_cp", "in_pool"]].sum().reset_index()
    lv["pooled_coverage"] = lv.in_pool / lv.M_cp
    lv["cells_zero_coverage"] = df.groupby("level").apply(lambda g: int((g.in_pool == 0).sum())).values
    lv["mean_items_per_turn_pool_all_catalog_level"] = lv.level.map(per_turn)
    lv["backbone"] = label
    return df, lv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    t0 = time.time()
    ctx = KB.KbrdContext()
    S, G = ctx.S, ctx.G
    sp = {s: (len(v), len({t.conv for t in v}), sum(len(t.event_ids) for t in v)) for s, v in ctx.split.items()}
    assert sp["warm"][:2] == (1357, 530) and sp["tune"][:2] == (437, 177) and sp["heldout"][:2] == (492, 176), sp

    # ---------------- Step 1 audit
    kgsf_wt = D6.load_turns(S.row_of, ("warm", "tune"))
    std = lambda ts: np.array([np.std(t.score) for t in ts])
    kb_std, kg_std = std(ctx.split["tune"]), std([t for t in kgsf_wt if t.split == "tune"])
    kb_cov = float(np.mean(np.concatenate([t.kg_rank > 0 for t in ctx.turns])))
    kg_cov = float(np.mean(np.concatenate([t.kg_rank > 0 for t in kgsf_wt])))
    audit = {
        "paths": {k: str(v.relative_to(ROOT)).replace("\\", "/") for k, v in KB.KBRD_PATHS.items()},
        "sha256": {k: X.sha256(v) for k, v in KB.KBRD_PATHS.items()},
        **ctx.info, "turns": len(ctx.turns), "conversations": len({t.conv for t in ctx.turns}),
        "split_turns_convs_events": sp,
        "kbrd_tune_top500_score_std": {"median": float(np.median(kb_std)), "mean": float(kb_std.mean()),
                                       "p05": float(np.quantile(kb_std, .05)), "p95": float(np.quantile(kb_std, .95))},
        "kgsf_tune_top500_score_std": {"median": float(np.median(kg_std)), "mean": float(kg_std.mean()),
                                       "p05": float(np.quantile(kg_std, .05)), "p95": float(np.quantile(kg_std, .95))},
        "kg_support_rate_kbrd_pools_all_val": kb_cov, "kg_support_rate_kgsf_pools_warm_tune": kg_cov,
        "kbrd_test_files_opened": False,
    }

    # ---------------- Step 2a reachability + K3 (warm + tune)
    wt = ctx.split["warm"] + ctx.split["tune"]
    cell_kb, lv_kb = reachability(wt, S, "KBRD")
    cell_kg, lv_kg = reachability(kgsf_wt, S, "KGSF")
    reach_cells = pd.concat([cell_kb, cell_kg], ignore_index=True)
    reach = pd.concat([lv_kb, lv_kg], ignore_index=True)
    k3 = K3.k3_table(K3.k3_counts(wt, S))
    k3_pairs = sum(len(t.targets) for t in wt)
    k3_inpool = sum(int(tg in set(map(int, t.ids))) for t in wt for tg in t.targets)
    del kgsf_wt

    # ---------------- Step 2b tune sweeps
    cov0 = ctx.base["tune"]["coverage_n5"]
    pts = []
    for w0 in W0S:
        for lam in LAMS:
            ev = ctx.run("tune", factory(S, "form1", lam, w0), 0.0, "R0", "zero")
            pts.append({"method": "Form1+K2" if w0 < 1 else "Form1", "w0": w0, "lam": lam, **X.flat(ev)})
    for name, SS in (("Cat_FairCo", S), ("Global_FairCo", G)):
        for lam in LAMS:
            ev = ctx.run("tune", factory(SS, "fairco", lam, 1.0), 0.0, "R0", "zero")
            pts.append({"method": name, "w0": 1.0, "lam": lam, **X.flat(ev)})
    for gm in GAMMAS:
        ev = H.run_xquad(ctx, "tune", "category_cells", gm)
        pts.append({"method": "xQuAD_Cat", "w0": 1.0, "lam": gm, **X.flat(ev)})
    P = pd.DataFrame(pts)

    sel = {}
    for m in P.method.unique():
        g = P[P.method == m].drop(columns=["method"])
        grid = GAMMAS if m == "xQuAD_Cat" else LAMS
        wg = [w for w in W0S if w < 1] if m == "Form1+K2" else [1.0]
        rp = KB.robust_pick(g, grid, wg, cov0)
        sel[m] = {"rule": "robust", **rp} if rp else {"rule": "robust", "selected_at_joint_r": np.nan}
        if m in ("Form1+K2", "Form1"):
            fp = KB.frontier_pick(g, 0.98, cov0)
            sel[m + "-Bal"] = {"rule": "frontier_joint_0.98", "selected_at_joint_r": 0.98, **fp.to_dict()} \
                if fp is not None else {"rule": "frontier_joint_0.98", "selected_at_joint_r": np.nan}
    SEL = pd.DataFrame([{"system": k, **v} for k, v in sel.items()])
    # tune frontier (joint) for context
    fr = []
    for m in P.method.unique():
        for r in (0.99, 0.98, 0.97, 0.95):
            b = KB.frontier_pick(P[P.method == m], r, cov0)
            fr.append({"method": m, "joint_r": r, "feasible": b is not None, **({} if b is None else b.drop(labels=["method"]).to_dict())})
    FR = pd.DataFrame(fr)

    # ---------------- Step 2c held-out, once
    def held_run(name):
        s = sel[name]
        if not np.isfinite(s.get("selected_at_joint_r", np.nan)):
            return None
        m = name.replace("-Bal", "")
        if m == "xQuAD_Cat":
            return H.run_xquad(ctx, "heldout", "category_cells", s["lam"])
        SS = G if m == "Global_FairCo" else S
        kind = "form1" if m.startswith("Form1") else "fairco"
        return ctx.run("heldout", factory(SS, kind, s["lam"], s["w0"]), 0.0, "R0", "zero")

    bh = ctx.base["heldout"]
    evs = {"A0": {**bh, "recall_retention": 1.0, "ndcg_retention": 1.0, "mrr_retention": 1.0,
                  "reduction_pct_n5": 0.0, "reduction_pct_n3": 0.0}}
    names = {"Form1+K2": "KBRD-KG-FairCRS", "Form1+K2-Bal": "KBRD-KG-FairCRS-Bal", "Form1": "Abl-NoKG-Prim",
             "Form1-Bal": "Abl-NoKG-Bal", "Cat_FairCo": "Cat-FairCo", "Global_FairCo": "Global-FairCo",
             "xQuAD_Cat": "xQuAD-Cat"}
    for k, lab in names.items():
        ev = held_run(k)
        if ev is not None:
            evs[lab] = ev
    cols = ["Recall@10", "recall_retention", "NDCG@10", "ndcg_retention", "MRR@10", "mrr_retention",
            "F_n5", "reduction_pct_n5", "F_n3", "reduction_pct_n3", "C_L_plus_n5", "coverage_n5",
            "zero_exposure_cells_n5", "mean_theta_min_n5", "worst_theta_min_n5", "mean_gini_n5"]
    MAIN = pd.DataFrame([{"system": k, **{c: X.flat(v).get(c, np.nan) for c in cols}} for k, v in evs.items()])
    pb = H.PairedBootstrap(ctx.split["heldout"], {k: v["_lists"] for k, v in evs.items()}, [S, ctx.S3], REPS, SEED)
    pairs = [("KBRD-KG-FairCRS", "A0"), ("KBRD-KG-FairCRS", "Abl-NoKG-Prim"), ("KBRD-KG-FairCRS", "Cat-FairCo"),
             ("KBRD-KG-FairCRS-Bal", "A0"), ("KBRD-KG-FairCRS-Bal", "Abl-NoKG-Bal"), ("KBRD-KG-FairCRS-Bal", "Cat-FairCo"),
             ("KBRD-KG-FairCRS", "Global-FairCo"), ("KBRD-KG-FairCRS", "xQuAD-Cat"), ("Cat-FairCo", "A0")]
    CON = pd.DataFrame([pb.contrast(x, y) for x, y in pairs if x in evs and y in evs])

    # ---------------- write
    a.out.mkdir(parents=True)
    import json as _json
    (a.out / "step1_audit.json").write_text(_json.dumps(audit, indent=2, default=str), encoding="utf-8")
    reach.to_csv(a.out / "step2a_reachability_by_level.csv", index=False)
    reach_cells.to_csv(a.out / "step2a_reachability_cells.csv", index=False)
    k3.to_csv(a.out / "step2a_K3_warm_tune.csv", index=False)
    P.to_csv(a.out / "step2b_tune_points.csv", index=False)
    FR.to_csv(a.out / "step2b_tune_joint_frontier.csv", index=False)
    SEL.to_csv(a.out / "step2b_selected_configs.csv", index=False)
    MAIN.to_csv(a.out / "step2c_heldout_main_table.csv", index=False)
    CON.to_csv(a.out / "step2c_heldout_paired_contrasts.csv", index=False)
    X.write_manifest(a.out, "23.09_kbrd_validation_check", Path(__file__), {
        "backbone": "KBRD", "split_scored": "KBRD validation: warm+tune (audit, K3), tune (selection), held-out (one evaluation)",
        "test_loaded": False, "kbrd_test_accessed": False, "kgsf_test_accessed": False,
        "kbrd_inputs_sha256": audit["sha256"], "kg_evidence": "R0_filtered retrieval lists (22.35B), kappa = exp(-rank/50)",
        "kg_lookup_mismatches_vs_22_35B": ctx.info["kg_lookup_mismatches_vs_22_35B"],
        "A0_tune": {k: ctx.base["tune"][k] for k in ("Recall@10", "NDCG@10", "F_n5", "coverage_n5")},
        "A0_heldout": {k: bh[k] for k in ("Recall@10", "NDCG@10", "F_n5", "coverage_n5")},
        "coverage_floor_tune": cov0, "lambda_grid": LAMS, "w0_grid": W0S, "gamma_grid": GAMMAS,
        "selection_rules": {"primary": "23.07 robust neighbourhood rule (joint r 0.98, else 0.97)",
                            "Bal": "min F_n5 on the joint r = 0.98 tune frontier"},
        "selected": {k: {kk: sel[k].get(kk) for kk in ("rule", "selected_at_joint_r", "w0", "lam")} for k in sel},
        "parameters_tuned_on_heldout": False, "ledger_init": "zero", "tau_q": 0.0, "form_alpha": 0.0,
        "bootstrap": {"reps": REPS, "seed": SEED, "unit": "conversation", "paired": True},
        "runtime_s": round(time.time() - t0, 1)})

    pd.set_option("display.width", 320, "display.max_columns", 60, "display.max_rows", 500,
                  "display.float_format", "{:.4f}".format)
    import json as _j
    print("AUDIT\n", _j.dumps(audit, indent=1, default=str))
    print("\nREACHABILITY\n", reach.to_string(index=False))
    print(f"\nK3 warm+tune pairs={k3_pairs} in_top500={k3_inpool}\n", k3.to_string(index=False))
    print("\nA0 tune", {k: round(ctx.base['tune'][k], 4) for k in ("Recall@10", "NDCG@10", "MRR@10", "F_n5", "coverage_n5")})
    fc = ["method", "joint_r", "feasible", "w0", "lam", "F_n5", "recall_retention", "ndcg_retention", "coverage_n5",
          "zero_exposure_cells_n5", "mean_theta_min_n5"]
    print("\nTUNE FRONTIER\n", FR[fc].to_string(index=False))
    print("\nSELECTED\n", SEL[["system", "rule", "selected_at_joint_r", "w0", "lam", "F_n5", "recall_retention",
                               "ndcg_retention", "coverage_n5", "zero_exposure_cells_n5"]].to_string(index=False))
    print("\nHELDOUT MAIN\n", MAIN.to_string(index=False))
    print("\nHELDOUT CONTRASTS\n", CON.to_string(index=False))
    print(f"\nruntime {time.time() - t0:.0f}s Output: {a.out}")


if __name__ == "__main__":
    main()
