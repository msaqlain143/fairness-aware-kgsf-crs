#!/usr/bin/env python
"""Experiment 23.08: one held-out validation confirmation of the configurations locked after 23.07.

No parameter is tuned or swept here: each system below is a single fixed configuration chosen on
tune (23.07). Held-out validation only (492 turns, 176 conversations, 624 events), zero-initialised
ledgers, tau_q = 0, alpha = 0, KG evidence kappa = kg_confidence from the R0_filtered q file.
S3 n_min = 5 is primary and S3 n_min = 3 is the sensitivity check.

TEST-SPLIT LOCK: the independent test (results_final_test_m2) is never read; data.guard refuses it.

Paired conversation-cluster bootstrap: 2000 replicates, seed 2308, one draw shared by all systems.
A contrast X vs Y uses, per replicate, the categories comparable for both (C_L+(X) ∩ C_L+(Y)).

Run: .venv/Scripts/python.exe 23_08_heldout_confirmation.py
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
from revised_faircrs import heldout_2308 as H
from revised_faircrs import rerank

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_08_heldout"
REPS, SEED = 2000, 2308

# Locked on tune in 23.07 (recommended_operating_points.csv); not to be changed after seeing held-out.
LOCKED = {
    "A0": {"kind": "baseline"},
    "KG-FairCRS": {"kind": "deficit", "S": "cat", "form": "form1", "alpha": 0.0, "w0": 0.75, "lam": 6.0, "history": True},
    "KG-FairCRS-Bal": {"kind": "deficit", "S": "cat", "form": "form1", "alpha": 0.0, "w0": 0.50, "lam": 12.0, "history": True},
    "Abl-NoKG-Prim": {"kind": "deficit", "S": "cat", "form": "form1", "alpha": 0.0, "w0": 1.0, "lam": 4.0, "history": True},
    "Abl-NoKG-Bal": {"kind": "deficit", "S": "cat", "form": "form1", "alpha": 0.0, "w0": 1.0, "lam": 6.0, "history": True},
    "Abl-NoCat": {"kind": "deficit", "S": "global", "form": "form1", "alpha": 0.0, "w0": 0.75, "lam": 6.0, "history": True},
    "Abl-NoHist": {"kind": "deficit", "S": "cat", "form": "form1", "alpha": 0.0, "w0": 0.75, "lam": 6.0, "history": False},
    "Cat-FairCo": {"kind": "fairco", "S": "cat", "norm": "Vc", "w0": 1.0, "lam": 8.0},
    "Cat-FairCo+K2": {"kind": "fairco", "S": "cat", "norm": "Vc", "w0": 0.50, "lam": 16.0},
    "Global-FairCo": {"kind": "fairco", "S": "global", "norm": "Vc", "w0": 1.0, "lam": 1.0},
    "xQuAD-Cat": {"kind": "xquad", "variant": "category_cells", "gamma": 0.4},
    "xQuAD-S3": {"kind": "xquad", "variant": "S3_3level", "gamma": 0.1},
}
CONTRASTS = [("KG-FairCRS", "A0"), ("KG-FairCRS", "Abl-NoKG-Prim"), ("KG-FairCRS", "Cat-FairCo"),
             ("KG-FairCRS-Bal", "A0"), ("KG-FairCRS-Bal", "Abl-NoKG-Bal"), ("KG-FairCRS-Bal", "Cat-FairCo"),
             ("KG-FairCRS", "Global-FairCo"), ("KG-FairCRS", "xQuAD-Cat")]
# A0 on held-out as recorded by 23.02 (experiment_23_02_f2/heldout_bootstrap_ci.csv): regression check.
A0_HELDOUT_23_02 = {"Recall@10": 0.20192307692307693, "NDCG@10": 0.10739879282517034, "F_n5": 8.312767854086877}


def factory(ctx, cfg):
    S = ctx.S if cfg.get("S") == "cat" else ctx.G
    if cfg["kind"] == "deficit":
        base = lambda: rerank.DeficitController(S, cfg["form"], cfg["alpha"], cfg["lam"], history=cfg["history"])
    else:
        base = lambda: rerank.FairCoController(S, cfg["lam"], cfg["norm"])
    return (lambda: Dg.KGModulated(base(), cfg["w0"])) if cfg["w0"] != 1.0 else base


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    t0 = time.time()
    ctx = H.HeldoutContext()
    turns = ctx.split["heldout"]
    n_conv = len({t.conv for t in turns})
    assert (len(turns), n_conv, ctx.n_events) == (492, 176, 624), (len(turns), n_conv, ctx.n_events)
    b = ctx.base["heldout"]
    for k, v in A0_HELDOUT_23_02.items():
        assert abs(b[k] - v) < 1e-9, f"A0 held-out {k} differs from 23.02: {b[k]} vs {v}"

    evs = {}
    for name, cfg in LOCKED.items():
        if cfg["kind"] == "baseline":
            ev = dict(b)
            ev.update({"recall_retention": 1.0, "ndcg_retention": 1.0, "mrr_retention": 1.0,
                       "reduction_pct_n5": 0.0, "reduction_pct_n3": 0.0})
        elif cfg["kind"] == "xquad":
            ev = H.run_xquad(ctx, "heldout", cfg["variant"], cfg["gamma"])
        else:
            ev = ctx.run("heldout", factory(ctx, cfg), 0.0, "R0", "zero")
        evs[name] = ev

    # main table
    cols = ["Recall@10", "recall_retention", "NDCG@10", "ndcg_retention", "MRR@10", "mrr_retention",
            "F_n5", "F_common_n5", "F_common_A0_n5", "common_categories_n5", "reduction_pct_n5",
            "F_n3", "reduction_pct_n3", "C_L_plus_n5", "coverage_n5", "zero_exposure_cells_n5",
            "mean_theta_min_n5", "worst_theta_min_n5", "mean_gini_n5",
            "coverage_n3", "zero_exposure_cells_n3", "mean_theta_min_n3", "worst_theta_min_n3", "mean_gini_n3"]
    main_tab = pd.DataFrame([{"system": k, **{c: X.flat(v).get(c, np.nan) for c in cols}} for k, v in evs.items()])

    # A3-equivalent sanity: Abl-NoHist must reproduce A0 (alpha = 0 and a fresh ledger give d = 0)
    nohist_equals_a0 = all(np.array_equal(x, y) for x, y in zip(evs["Abl-NoHist"]["_lists"], b["_lists"]))

    # paired bootstrap
    pb = H.PairedBootstrap(turns, {k: v["_lists"] for k, v in evs.items()}, [ctx.S, ctx.S3], REPS, SEED)
    con = pd.DataFrame([pb.contrast(x, y) for x, y in CONTRASTS])
    vsA0 = pd.DataFrame([pb.contrast(k, "A0") for k in LOCKED if k != "A0"])

    # per-category win/loss vs A0 (shared comparable categories)
    wl_rows = []
    for name in ("KG-FairCRS", "KG-FairCRS-Bal"):
        for tag in ("n5", "n3"):
            t1, t0_ = evs[name][f"terms_{tag}"], b[f"terms_{tag}"]
            for c in sorted(t1):
                if t1[c]["in_C_L_plus"] and t0_[c]["in_C_L_plus"]:
                    wl_rows.append({"system": name, "structure": tag, "category": c, "D_c": t1[c]["D_c"],
                                    "D_c_A0": t0_[c]["D_c"], "theta_min": t1[c]["theta_min"],
                                    "theta_min_A0": t0_[c]["theta_min"],
                                    "result": "win" if t1[c]["D_c"] < t0_[c]["D_c"] else
                                    ("tie" if t1[c]["D_c"] == t0_[c]["D_c"] else "REGRESSION")})
    wl = pd.DataFrame(wl_rows)

    a.out.mkdir(parents=True)
    main_tab.to_csv(a.out / "heldout_main_table.csv", index=False)
    con.to_csv(a.out / "heldout_paired_contrasts.csv", index=False)
    vsA0.to_csv(a.out / "heldout_all_systems_vs_A0.csv", index=False)
    wl.to_csv(a.out / "heldout_per_category_vs_A0.csv", index=False)
    lists = [{"system": k, "source_record_index": t.sid, "conv_id": t.conv, "top10_movie_ids": json.dumps(list(map(int, l)))}
             for k, v in evs.items() for t, l in zip(turns, v["_lists"])]
    pd.DataFrame(lists).to_csv(a.out / "heldout_displayed_lists.csv", index=False)
    X.write_manifest(a.out, "23.08_heldout_confirmation", Path(__file__), {
        "split_scored": "heldout validation only", "heldout_loaded": True, "test_loaded": False,
        "warm_tune_scored": False, "heldout_turns": len(turns), "heldout_conversations": n_conv,
        "heldout_events": ctx.n_events, "heldout_pairs": b["pairs"], "ledger_init": "zero", "tau_q": 0.0,
        "kg_evidence": "kappa = kg_confidence (R0_filtered q file)", "structures": {"primary": "S3 n_min=5", "sensitivity": "S3 n_min=3"},
        "locked_configurations": LOCKED, "locked_from": "results_revised_23/experiment_23_07_tune_final/recommended_operating_points.csv",
        "parameters_tuned_on_heldout": False, "form2_run": False, "contrasts": [f"{x} vs {y}" for x, y in CONTRASTS],
        "bootstrap": {"reps": REPS, "seed": SEED, "unit": "conversation", "paired": True,
                      "F_contrast_set": "per replicate C_L+(X) ∩ C_L+(Y)"},
        "A0_regression_check_vs_23_02": True, "abl_nohist_identical_to_A0": nohist_equals_a0,
        "runtime_s": round(time.time() - t0, 1)})

    pd.set_option("display.width", 320, "display.max_columns", 60, "display.max_rows", 500,
                  "display.float_format", "{:.4f}".format)
    print(f"held-out: turns={len(turns)} convs={n_conv} events={ctx.n_events} pairs={b['pairs']}  Abl-NoHist==A0: {nohist_equals_a0}")
    print("\nMAIN\n", main_tab.to_string(index=False))
    print("\nCONTRASTS\n", con.to_string(index=False))
    print("\nALL vs A0\n", vsA0.to_string(index=False))
    for name in ("KG-FairCRS", "KG-FairCRS-Bal"):
        for tag in ("n5", "n3"):
            s = wl[(wl.system == name) & (wl.structure == tag)]
            reg = s[s.result == "REGRESSION"].category.tolist()
            print(f"WINLOSS {name} {tag}: wins {int((s.result == 'win').sum())}/{len(s)}, "
                  f"ties {int((s.result == 'tie').sum())}, regressions {len(reg)} {reg}")
    print("\n", wl.to_string(index=False))
    print(f"\nruntime {time.time() - t0:.0f}s Output: {a.out}")


if __name__ == "__main__":
    main()
