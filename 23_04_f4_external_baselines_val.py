#!/usr/bin/env python
"""Experiment 23.04 F4: external post-ranking baselines under the identical C1-C3 protocol (validation only).

All baselines use the same frozen validation Top-500 pools, S3 merit, turn deduplication and
eligible sets I_tau^+ (KG-informed q >= the F2-selected tau_q).
  B1 FairCo (Morik et al., SIGIR 2020): amortised proportional controller,
     err(c,p) = max(0, m_{c,p} V_c - V_{c,p}), normalised by served turns ("turns") or by V_c ("Vc").
     Tuned on tune: lambda x norm x ledger init.
  B2 per-list calibrated reranker (Steck, RecSys 2018): greedy slot-wise
     (1 - gamma) norm(yhat) - gamma * KL change of the smoothed list exposure over P_c; gamma tuned on tune.
  A1 frozen 22.35F A1 (22.16) slates, rescored under the same turn-deduplicated S3 protocol
     (first list per turn; not re-run, so it keeps its own 22.35F gate and history).
Selection rule as in F2: Recall@10 and NDCG@10 retention >= 0.95 on tune, maximising the
common-set F reduction, plus a coverage non-degradation guard (tune coverage at S3, n_min=5,
>= A0's). The guard was added after run 1 showed that B2 can "win" by dropping categories from
C_L+. It does not change the F2 or B1 selections (checked and recorded in the manifest). If no
B2 gamma passes the guard, B2 is evaluated at its maximum-coverage, retention-feasible gamma
and flagged as guard_failed. Edge winners trigger one outward extension. Then one held-out evaluation.

Run: .venv/Scripts/python.exe 23_04_f4_external_baselines_val.py
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import pandas as pd

from revised_faircrs import data
from revised_faircrs import experiment as X
from revised_faircrs import rerank

ROOT = Path(__file__).resolve().parent
F2 = ROOT / "results_revised_23" / "experiment_23_02_f2" / "selected_config.json"
OUT = ROOT / "results_revised_23" / "experiment_23_04_f4"
FAIRCO_LAMS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0, 120.0]
FAIRCO_EXT = {"hi": [250.0, 500.0], "lo": [0.05, 0.025]}
GAMMAS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    sel = json.loads(F2.read_text(encoding="utf-8"))
    tau = float(sel["tau_q"])
    ctx = X.Context()
    S = ctx.S

    # ---------------- B1 FairCo
    def fairco(lam, norm, init, split="tune"):
        return ctx.run(split, lambda: rerank.FairCoController(S, lam, norm), tau, "R0", init)

    rows = [{"lam": l, "norm": n, "init": i, **X.flat(fairco(l, n, i))}
            for l, n, i in itertools.product(FAIRCO_LAMS, ("turns", "Vc"), ("zero", "warm"))]
    g1 = pd.DataFrame(rows)
    cov0 = ctx.base["tune"]["coverage_n5"]
    b1 = X.select(g1, 0.95, cov0)
    b1_noguard = X.select(g1, 0.95)
    ext = []
    if b1 is not None and b1.lam in (max(FAIRCO_LAMS), min(FAIRCO_LAMS)):
        add = FAIRCO_EXT["hi"] if b1.lam == max(FAIRCO_LAMS) else FAIRCO_EXT["lo"]
        g1 = pd.concat([g1, pd.DataFrame([{"lam": l, "norm": b1.norm, "init": b1.init,
                                           **X.flat(fairco(l, b1.norm, b1.init))} for l in add])], ignore_index=True)
        ext.append({"baseline": "B1", "trigger_lam": b1.lam, "added": add})
        b1 = X.select(g1, 0.95, cov0)

    # ---------------- B2 calibrated
    g2 = pd.DataFrame([{"gamma": gm, **X.flat(ctx.run("tune", None, tau, "R0", "zero", calibrate=(S, gm)))}
                       for gm in GAMMAS])
    b2 = X.select(g2, 0.95, cov0)
    b2_guard_failed = b2 is None
    if b2_guard_failed:
        feas = g2[(g2.recall_retention >= 0.95 - 1e-12) & (g2.ndcg_retention >= 0.95 - 1e-12)]
        b2 = feas.sort_values(["coverage_n5", "reduction_pct_n5"], ascending=[False, False]).iloc[0]

    # ---------------- A1 frozen 22.35F slates
    a1 = data.frozen_22_35F_slates("A1_22_16")

    # ---------------- N_FULL (F2 selection) for reference
    nfull = lambda: rerank.DeficitController(S, sel["form"], float(sel["alpha"]), float(sel["lam"]))  # noqa: E731

    systems = {}
    for split in ("tune", "heldout"):
        systems[(split, "A0")] = ctx.base[split]
        systems[(split, "N_FULL_revised_A3")] = ctx.run(split, nfull, tau, "R0", sel["init"])
        systems[(split, "A1_22_16_rescored")] = ctx.run_fixed_lists(split, a1)
        if b1 is not None:
            systems[(split, "B1_FairCo")] = fairco(float(b1.lam), b1.norm, b1.init, split)
        if b2 is not None:
            systems[(split, "B2_calibrated")] = ctx.run(split, None, tau, "R0", "zero", calibrate=(S, float(b2.gamma)))
    summary = pd.DataFrame([{"system": n, **X.flat(ev)} for (s, n), ev in systems.items()])
    held = {n: ev for (s, n), ev in systems.items() if s == "heldout"}
    ci = ctx.bootstrap("heldout", {k: v["_lists"] for k, v in held.items()})
    bt = X.bootstrap_table(ci, held)

    a.out.mkdir(parents=True)
    g1.to_csv(a.out / "B1_fairco_tune_grid.csv", index=False)
    g2.to_csv(a.out / "B2_calibrated_tune_grid.csv", index=False)
    summary.to_csv(a.out / "baselines_tune_and_heldout.csv", index=False)
    bt.to_csv(a.out / "heldout_bootstrap_ci.csv", index=False)
    f2grid = pd.read_csv(F2.parent / "tune_grid.csv")
    f2_check = {r: X.select(f2grid, r, cov0)[["form", "alpha", "lam", "tau_q", "init"]].to_dict()
                == X.select(f2grid, r)[["form", "alpha", "lam", "tau_q", "init"]].to_dict() for r in (0.95, 0.98)}
    chosen = {"tau_q_shared": tau, "coverage_guard_min": cov0,
              "coverage_guard_changes_F2_selection": {str(k): not v for k, v in f2_check.items()},
              "coverage_guard_changes_B1_selection": bool(b1_noguard is not None and
                                                          b1_noguard[["lam", "norm", "init"]].to_dict()
                                                          != b1[["lam", "norm", "init"]].to_dict()),
              "B2_guard_failed": bool(b2_guard_failed), "B1": None if b1 is None else {k: b1[k] for k in ("lam", "norm", "init")},
              "B2": None if b2 is None else {"gamma": float(b2.gamma)}, "extensions": ext,
              "B2_gamma_edges": (min(GAMMAS), max(GAMMAS)),
              "B1_lam_edges": (float(g1.lam.min()), float(g1.lam.max()))}
    (a.out / "selected_baselines.json").write_text(json.dumps(chosen, indent=2, default=str), encoding="utf-8")
    X.write_manifest(a.out, "23.04_F4_external_baselines_validation", Path(__file__),
                     {"selected": chosen, "bootstrap": {"reps": 2000, "seed": 2302, "unit": "conversation"},
                      "A1_source": "22.35F validated_fairness_evaluation_run_20261121 A1_22_16/R0 slates, first list per turn"})
    pd.set_option("display.width", 260, "display.max_columns", 60, "display.float_format", "{:.4f}".format)
    show = ["lam", "norm", "init", "Recall@10", "NDCG@10", "recall_retention", "ndcg_retention", "F_n5", "reduction_pct_n5"]
    print("B1 best per norm/init\n", pd.DataFrame([X.select(g, 0.95) for _, g in g1.groupby(["norm", "init"])])[show].to_string(index=False))
    print("B2 grid\n", g2[["gamma", "Recall@10", "NDCG@10", "recall_retention", "ndcg_retention", "F_n5", "reduction_pct_n5"]].to_string(index=False))
    print("selected", chosen)
    print(summary[["system", "split"] + X.REPORT_COLS].to_string(index=False))
    print(bt.to_string(index=False))
    print(f"Output: {a.out}")


if __name__ == "__main__":
    main()
