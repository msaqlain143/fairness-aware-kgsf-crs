#!/usr/bin/env python
"""Experiment 23.06: final tune-only diagnostic before anything is frozen.

SPLIT LOCK: Checks 1 and 3 score only the 437 tune turns (177 conversations) with zero-initialised
ledgers. Check 2 counts KG presence over warm + tune candidate pools (1,794 turns, 707
conversations); no reranking happens there. Held-out validation and the independent test are
never loaded.

Check 1  matched-utility frontier at tau_q = 0 for KG-modulated (K2) controllers:
         s'_i = yhat_i + lambda (w0 + (1 - w0) kappa_i) b_i, with w0 = 1 meaning no KG, for Form 1,
         Form 2 (alpha = 0) and Cat-FairCo (V_c-normalised), each with and without inverse-exposure
         spreading (b_i / (1 + x_i^pre)); Global-FairCo as a reference.
Check 2  K3 tail-target KG precision on warm + tune, with Fisher exact p-values, Wilson CIs, Katz
         risk-ratio CIs and a paired conversation-cluster bootstrap CI of the lift.
Check 3  per-list (non-amortised) xQuAD popularity reranker (Abdollahpouri et al., FLAIRS 2019):
         S3 3-level, binary tail and category-cell variants; gamma sweep on tune.

Run: .venv/Scripts/python.exe 23_06_tune_k2_and_xquad.py
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from revised_faircrs import diagnostics as Dg
from revised_faircrs import diagnostics_2306 as D6
from revised_faircrs import experiment as X
from revised_faircrs import rerank

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_06_diag"
LAMS = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0]
W0S = [0.0, 0.15, 0.25, 0.5, 0.75, 1.0]
TARGETS = [0.99, 0.98, 0.97, 0.95]
GAMMAS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
XQ_VARIANTS = ["S3_3level", "binary_tail", "category_cells"]
BANDS = [(1, 10), (11, 100), (101, 500), (1, 500)]
BOOT_REPS, BOOT_SEED = 2000, 2302


def k3_counts(turns, S):
    """Per (conversation, level, band): targets, targets with KG rank > 0, non-targets, non-targets with KG."""
    rec = []
    for t in turns:
        lv = S.level[t.rows]
        tg = set(t.targets)
        is_t = np.array([int(i) in tg for i in t.ids])
        kg = t.kg_rank > 0
        for p in (0, 1, 2):
            for lo, hi in BANDS:
                sl = slice(lo - 1, hi)
                m, it, k = lv[sl] == p, is_t[sl], kg[sl]
                rec.append((t.conv, p, f"{lo}-{hi}", int((m & it).sum()), int((m & it & k).sum()),
                            int((m & ~it).sum()), int((m & ~it & k).sum())))
    return pd.DataFrame(rec, columns=["conv", "level", "band", "t", "tk", "n", "nk"])


def k3_table(cnt):
    convs = np.array(sorted(cnt.conv.unique()))
    rng = np.random.default_rng(BOOT_SEED)
    draws = [rng.integers(0, len(convs), len(convs)) for _ in range(BOOT_REPS)]
    out = []
    for (p, band), g in cnt.groupby(["level", "band"], sort=False):
        per = g.groupby("conv")[["t", "tk", "n", "nk"]].sum().reindex(convs, fill_value=0).to_numpy(float)
        t, tk, n, nk = per.sum(axis=0)
        pt, pn = (tk / t if t else np.nan), (nk / n if n else np.nan)
        lift = pt / pn if t and nk else np.nan
        _, pval = fisher_exact([[int(tk), int(t - tk)], [int(nk), int(n - nk)]]) if t else (np.nan, np.nan)
        wl, wh = D6.wilson(tk, t)
        kl, kh = D6.katz_rr_ci(tk, t, nk, n)
        bl = []
        for d in draws:
            s = per[d].sum(axis=0)
            if s[0] > 0 and s[3] > 0:
                bl.append((s[1] / s[0]) / (s[3] / s[2]))
        bl = np.asarray(bl)
        out.append({"level": p, "level_label": {0: "L1 {0-1}", 1: "L2 {2-5}", 2: "L3 {>=6}"}[p], "band": band,
                    "targets": int(t), "targets_kg": int(tk), "nontargets": int(n), "nontargets_kg": int(nk),
                    "P_kg_given_target": pt, "wilson_lo": wl, "wilson_hi": wh, "P_kg_given_nontarget": pn,
                    "lift": lift, "katz_lo": kl, "katz_hi": kh,
                    "boot_lo": np.quantile(bl, 0.025) if len(bl) else np.nan,
                    "boot_hi": np.quantile(bl, 0.975) if len(bl) else np.nan,
                    "boot_valid_reps": len(bl), "fisher_p": pval})
    return pd.DataFrame(out)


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

    # ---------------- Check 1
    inner = {"Form1": lambda l: rerank.DeficitController(S, "form1", 0.0, l),
             "Form2": lambda l: rerank.DeficitController(S, "form2", 0.0, l),
             "Cat_FairCo": lambda l: rerank.FairCoController(S, l, "Vc")}

    def factory(f, lam, w0, spread):
        def mk():
            c = Dg.KGModulated(f(lam), w0) if w0 != 1.0 else f(lam)
            return Dg.SpreadWrapper(c, n_items) if spread else c
        return mk

    pts = []
    for name, f in inner.items():
        for spread in (False, True):
            for w0 in W0S:
                for lam in LAMS:
                    ev = ctx.run("tune", factory(f, lam, w0, spread), 0.0, "R0", "zero")
                    pts.append({"method": name, "spread": spread, "w0": w0, "lam": lam, **X.flat(ev)})
    for spread in (False, True):
        for lam in LAMS:
            ev = ctx.run("tune", factory(lambda l: rerank.FairCoController(G, l, "Vc"), lam, 1.0, spread),
                         0.0, "R0", "zero")
            pts.append({"method": "Global_FairCo", "spread": spread, "w0": 1.0, "lam": lam, **X.flat(ev)})
    c1 = pd.DataFrame(pts)
    c1["kg"] = np.where(c1.w0 < 1.0, "K2", "noKG")
    m_best = Dg.matched(c1, ["method", "spread"], TARGETS, cov0)          # best over (lam, w0)
    m_kg = Dg.matched(c1, ["method", "spread", "kg"], TARGETS, cov0)      # K2 (w0 < 1) vs no-KG
    m_w0 = Dg.matched(c1, ["method", "spread", "w0"], TARGETS, cov0)      # per w0

    # K2 vs no-KG comparison
    cmp_rows = []
    for (meth, spread), g in m_kg[m_kg.method != "Global_FairCo"].groupby(["method", "spread"], sort=False):
        for r in TARGETS:
            k = g[(g.kg == "K2") & (g.target_recall_retention == r)].iloc[0]
            n = g[(g.kg == "noKG") & (g.target_recall_retention == r)].iloc[0]
            row = {"method": meth, "spread": spread, "target": r}
            for tag, s in (("K2", k), ("noKG", n)):
                for c in ("F_n5", "w0", "lam", "coverage_n5", "zero_exposure_cells_n5", "mean_theta_min_n5", "NDCG@10"):
                    row[f"{tag}_{c}"] = s.get(c, np.nan) if s.feasible else np.nan
            row["dF_K2_minus_noKG"] = row["K2_F_n5"] - row["noKG_F_n5"]
            cmp_rows.append(row)
    cmp = pd.DataFrame(cmp_rows)

    # ---------------- Check 2 (warm + tune pools; counting only)
    wt = D6.load_turns(S.row_of, ("warm", "tune"))
    n_wt_turns, n_wt_convs = len(wt), len({t.conv for t in wt})
    split_counts = pd.Series([t.split for t in wt]).value_counts().to_dict()
    assert set(split_counts) == {"warm", "tune"}
    k3 = k3_table(k3_counts(wt, S))
    pairs = sum(len(t.targets) for t in wt)
    in_pool = sum(int(tg in set(map(int, t.ids))) for t in wt for tg in t.targets)
    del wt

    # ---------------- Check 3: xQuAD
    c3 = []
    for v in XQ_VARIANTS:
        for gm in GAMMAS:
            ev = D6.run_xquad(ctx, v, gm)
            c3.append({"method": f"xQuAD_{v}", "spread": False, "w0": np.nan, "lam": gm, "gamma": gm, **X.flat(ev)})
    c3 = pd.DataFrame(c3)
    m_xq = Dg.matched(c3, ["method"], TARGETS, cov0)
    m_xq["spread"] = False
    combined = pd.concat([m_best, m_xq], ignore_index=True)

    # ---------------- write
    a.out.mkdir(parents=True)
    c1.to_csv(a.out / "check1_points.csv", index=False)
    m_best.to_csv(a.out / "check1_matched_best.csv", index=False)
    m_kg.to_csv(a.out / "check1_matched_K2_vs_noKG.csv", index=False)
    m_w0.to_csv(a.out / "check1_matched_per_w0.csv", index=False)
    cmp.to_csv(a.out / "check1_K2_vs_noKG_comparison.csv", index=False)
    k3.to_csv(a.out / "check2_K3_warm_tune.csv", index=False)
    c3.to_csv(a.out / "check3_xquad_points.csv", index=False)
    combined.to_csv(a.out / "check3_matched_combined.csv", index=False)
    X.write_manifest(a.out, "23.06_tune_k2_and_xquad", Path(__file__), {
        "split_scored": "tune only (Checks 1, 3); warm + tune pools counted, not reranked (Check 2)",
        "heldout_loaded": False, "test_loaded": False, "test_split_accessed": False,
        "tune_turns": len(ctx.turns), "tune_conversations": len({t.conv for t in ctx.turns}),
        "check2_turns": n_wt_turns, "check2_conversations": n_wt_convs, "check2_split_turns": split_counts,
        "check2_pairs": pairs, "check2_targets_in_top500": in_pool, "ledger_init": "zero",
        "A0_tune": {k: ctx.base["tune"][k] for k in ("Recall@10", "NDCG@10", "F_n5", "F_n3", "coverage_n5")},
        "coverage_floor": cov0, "lambda_grid": LAMS, "w0_grid": W0S, "gamma_grid": GAMMAS,
        "retention_targets": TARGETS, "form_alpha": 0.0, "kappa": "kg_confidence = exp(-kg_rank/50), 0 if no KG rank",
        "xquad_norm": "min-max over the Top-500 pool", "bootstrap": {"reps": BOOT_REPS, "seed": BOOT_SEED,
                                                                    "unit": "conversation"},
        "matching": "step frontier: min F_n5 among points with recall retention >= target and coverage >= floor",
        "runtime_s": round(time.time() - t0, 1)})

    pd.set_option("display.width", 280, "display.max_columns", 50, "display.max_rows", 500,
                  "display.float_format", "{:.4f}".format)
    cols = ["w0", "lam", "recall_retention", "NDCG@10", "F_n5", "F_n3", "coverage_n5", "zero_exposure_cells_n5",
            "mean_theta_min_n5", "mean_gini_n5"]
    print("A0 tune:", {k: round(ctx.base['tune'][k], 4) for k in ("Recall@10", "NDCG@10", "F_n5", "F_n3", "coverage_n5", "mean_gini_n5")})
    print("\nCHECK 1 matched (best over lam, w0)\n", m_best[["method", "spread", "target_recall_retention", "feasible"] + cols].to_string(index=False))
    print("\nCHECK 1 K2 vs noKG\n", cmp.to_string(index=False))
    piv = m_w0[m_w0.method != "Global_FairCo"].pivot_table(index=["method", "spread", "w0"], columns="target_recall_retention", values="F_n5")
    print("\nCHECK 1 F_n5 per w0\n", piv.to_string())
    print(f"\nCHECK 2 warm+tune turns={n_wt_turns} convs={n_wt_convs} splits={split_counts} pairs={pairs} in_top500={in_pool}\n",
          k3.to_string(index=False))
    print("\nCHECK 3 xQuAD raw\n", c3[["method", "gamma"] + cols[2:]].to_string(index=False))
    print("\nCHECK 3 combined matched\n", combined[["method", "spread", "target_recall_retention", "feasible"] + cols].to_string(index=False))
    print(f"\nruntime {time.time() - t0:.0f}s Output: {a.out}")


if __name__ == "__main__":
    main()
