#!/usr/bin/env python
"""Experiment 23.02 F2: revised A3 tuned on the validation `tune` split (no test-split access).

Revised A3: the pre-display deficit targets the revised F(L) through intrinsic merit
m_{c,p} = M_{c,p} / M_c (M = |G_{c,p}|, S3, n_min = 5) and the exposure ledger V^pre_{c,p}.
There is no R_cg ledger. Bonus = lambda * mean of d over the item's comparable cells,
applied under C2 (eligibility-first, KG-informed q >= tau_q).

Grid (tune split only):
  deficit form/alpha : Form 1 (bounded ratio) and Form 2 (normalised chi^2 descent), alpha in {0, 1, 5}
  lambda             : {0.1, 0.25, 0.5, 1, 2, 4, 8, 15}  (KGSF per-turn score std ~ 0.98)
  tau_q              : {0.0002, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.01}
  ledger init        : zero | warm (controller pre-runs the warm split; never scored)
Selection: Recall@10 and NDCG@10 retention >= 0.95 vs A0 on tune; maximise the common-set
F reduction (S3, n_min = 5). The stricter >= 0.98 point is reported on tune. If the winner
sits on a lambda or tau_q edge, the grid is extended outward (logged) and selection is repeated.
The selected configuration is then evaluated once on the held-out split.

Run: .venv/Scripts/python.exe 23_02_f2_validation_tuning.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from revised_faircrs import experiment as X
from revised_faircrs import rerank

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_02_f2"
FORMS = [("form1", 0.0), ("form1", 1.0), ("form1", 5.0), ("form2", 0.0), ("form2", 1.0), ("form2", 5.0)]
LAMS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0]
TAUS = [0.0002, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.01]
INITS = ["zero", "warm"]
EXT = {"lam_hi": [25.0, 40.0], "lam_lo": [0.05, 0.025], "tau_hi": [0.02, 0.03], "tau_lo": [0.0001, 0.00005]}


def run_cfg(ctx, split, form, alpha, lam, tau, init):
    ev = ctx.run(split, lambda: rerank.DeficitController(ctx.S, form, alpha, lam), tau, "R0", init)
    return ev


def grid_rows(ctx, configs):
    rows = []
    for form, alpha, lam, tau, init in configs:
        ev = run_cfg(ctx, "tune", form, alpha, lam, tau, init)
        rows.append({"form": form, "alpha": alpha, "lam": lam, "tau_q": tau, "init": init, **X.flat(ev)})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    t0 = time.time()
    ctx = X.Context()

    # --- score scale inspection (tune + warm pools; validation only)
    sc = pd.DataFrame([{"split": t.split, "std": t.score.std(ddof=1), "range": np.ptp(t.score),
                        "gap_r10_r11": t.score[9] - t.score[10], "gap_r10_r50": t.score[9] - t.score[49],
                        "gap_r10_r100": t.score[9] - t.score[99], "gap_r1_r10": t.score[0] - t.score[9]}
                       for t in ctx.turns])
    scale = sc.groupby("split").median().reset_index()

    # --- C2 binding profile (lambda-independent)
    c2 = []
    for s in ("tune", "heldout"):
        for tau in sorted(set(TAUS + EXT["tau_lo"] + EXT["tau_hi"])):
            n = np.array([(t.q["R0"] >= tau).sum() for t in ctx.split[s]])
            c2.append({"split": s, "tau_q": tau, "mean_eligible": n.mean(), "median_eligible": float(np.median(n)),
                       "turns_lt_K_eligible": float((n < 10).mean()), "turns_zero_eligible": float((n == 0).mean())})
    c2 = pd.DataFrame(c2)

    # --- main grid on tune
    configs = [(f, al, l, t, i) for (f, al), l, t, i in itertools.product(FORMS, LAMS, TAUS, INITS)]
    rows = grid_rows(ctx, configs)
    grid = pd.DataFrame(rows)
    lams, taus = list(LAMS), list(TAUS)
    extensions = []
    for _ in range(2):  # boundary check and outward extension
        best = X.select(grid, 0.95)
        need = []
        if best.lam == max(lams):
            need += [("lam", v) for v in EXT["lam_hi"] if v not in lams]
        if best.lam == min(lams):
            need += [("lam", v) for v in EXT["lam_lo"] if v not in lams]
        if best.tau_q == max(taus):
            need += [("tau", v) for v in EXT["tau_hi"] if v not in taus]
        if best.tau_q == min(taus):
            need += [("tau", v) for v in EXT["tau_lo"] if v not in taus]
        if not need:
            break
        new_l = [v for k, v in need if k == "lam"]
        new_t = [v for k, v in need if k == "tau"]
        lams += new_l
        taus += new_t
        extra = [(best.form, best.alpha, l, t, best.init)
                 for l, t in itertools.product(sorted(set(lams)), sorted(set(taus)))
                 if not ((grid.form == best.form) & (grid.alpha == best.alpha) & (grid.lam == l)
                         & (grid.tau_q == t) & (grid.init == best.init)).any()]
        extensions.append({"trigger": {"lam": best.lam, "tau_q": best.tau_q}, "added_lam": new_l,
                           "added_tau_q": new_t, "configs_added": len(extra),
                           "scope": f"{best.form}/alpha={best.alpha}/init={best.init}"})
        grid = pd.concat([grid, pd.DataFrame(grid_rows(ctx, extra))], ignore_index=True)

    best95, best98 = X.select(grid, 0.95), X.select(grid, 0.98)
    lam_edges = (min(lams), max(lams))
    tau_edges = (min(taus), max(taus))
    interior = bool(lam_edges[0] < best95.lam < lam_edges[1] and tau_edges[0] < best95.tau_q < tau_edges[1])
    per_form = pd.DataFrame([X.select(g, 0.95) for _, g in grid.groupby(["form", "alpha", "init"])])
    per_init = pd.DataFrame([X.select(g, 0.95) for _, g in grid.groupby("init")])

    # --- single held-out evaluation of the selected configuration
    sel = {k: (best95[k].item() if hasattr(best95[k], "item") else best95[k])
           for k in ("form", "alpha", "lam", "tau_q", "init")}
    held = run_cfg(ctx, "heldout", sel["form"], sel["alpha"], sel["lam"], sel["tau_q"], sel["init"])
    tune_sel = run_cfg(ctx, "tune", sel["form"], sel["alpha"], sel["lam"], sel["tau_q"], sel["init"])
    evs = {"A0": ctx.base["heldout"], "A3_revised": held}
    ci = ctx.bootstrap("heldout", {k: v["_lists"] for k, v in evs.items()})
    bt = X.bootstrap_table(ci, evs)
    summary = pd.DataFrame([{"system": "A0", "split": "tune", **X.flat(ctx.base["tune"])},
                            {"system": "A3_revised", "split": "tune", **X.flat(tune_sel)},
                            {"system": "A0", "split": "heldout", **X.flat(ctx.base["heldout"])},
                            {"system": "A3_revised", "split": "heldout", **X.flat(held)}])

    a.out.mkdir(parents=True)
    scale.to_csv(a.out / "kgsf_score_scale_validation.csv", index=False)
    c2.to_csv(a.out / "c2_binding_profile.csv", index=False)
    grid.to_csv(a.out / "tune_grid.csv", index=False)
    per_form.to_csv(a.out / "tune_best_per_form_alpha_init.csv", index=False)
    per_init.to_csv(a.out / "tune_best_per_init.csv", index=False)
    summary.to_csv(a.out / "selected_tune_and_heldout.csv", index=False)
    bt.to_csv(a.out / "heldout_bootstrap_ci.csv", index=False)
    selected = {**sel, "qkey": "R0", "scheme": "S3", "n_min_controller": X.PRIMARY,
                "selection_rule": "tune: Recall@10 & NDCG@10 retention >= 0.95 vs A0; max common-set F reduction (S3 n_min=5)",
                "interior": interior, "lam_grid_edges": lam_edges, "tau_grid_edges": tau_edges,
                "grid_extensions": extensions,
                "tune": X.flat(tune_sel), "strict_0_98_point_tune": None if best98 is None else best98.to_dict()}
    (a.out / "selected_config.json").write_text(json.dumps(selected, indent=2, default=str), encoding="utf-8")
    X.write_manifest(a.out, "23.02_F2_revised_A3_validation_tuning", Path(__file__),
                     {"grid": {"forms": FORMS, "lambda": lams, "tau_q": taus, "init": INITS},
                      "configs_evaluated_on_tune": int(len(grid)), "heldout_evaluations": 1,
                      "bootstrap": {"reps": 2000, "seed": 2302, "unit": "conversation"},
                      "runtime_s": round(time.time() - t0, 1)})

    pd.set_option("display.width", 250, "display.max_columns", 50, "display.float_format", "{:.4f}".format)
    print("score scale (median per split)\n", scale.to_string(index=False))
    print("\nC2 binding\n", c2[c2.split == "tune"].to_string(index=False))
    show = ["form", "alpha", "lam", "tau_q", "init", "Recall@10", "NDCG@10", "recall_retention", "ndcg_retention",
            "F_n5", "reduction_pct_n5", "coverage_n5", "reduction_pct_n3", "mean_eligible", "fallback_turn_rate"]
    print("\nbest per form/alpha/init (>=0.95)\n", per_form[show].to_string(index=False))
    print("\nbest per init\n", per_init[show].to_string(index=False))
    print("\nSELECTED >=0.95:", sel, "interior:", interior, "extensions:", extensions)
    print("STRICT >=0.98:", None if best98 is None else best98[show].to_dict())
    print("\nselected tune/held-out\n", summary[["system", "split"] + X.REPORT_COLS].to_string(index=False))
    print("\nheld-out bootstrap\n", bt.to_string(index=False))
    print(f"\nconfigs={len(grid)} runtime={time.time() - t0:.0f}s  Output: {a.out}")


if __name__ == "__main__":
    main()
