#!/usr/bin/env python
"""Experiment 23.03 F3: controlled mechanism ablations of the F2-selected revised A3 (validation only).

Configurations (frozen F2 parameters; nothing is re-tuned):
  N0      frozen KGSF Top-10 (L^0)
  N_FULL  revised A3: S3 |G| merit, KG-informed C2, category-conditioned deficit, history
  N1      eligibility only: lambda = 0, C2 active
  N2      no category conditioning: one global S3-level ledger (merit = catalog level counts),
          bonus lambda * d_{pi(i)} for every eligible item; scored on the category-conditioned F
  N3      no KG evidence in q: eligibility on softmax(KGSF) q, same tau_q
  N4      no exposure history: fresh ledger every turn (both deficit forms then give d = 0, so N4 = N1)
  N5      no eligibility gate: tau_q = 0, the same lambda bonus over all 500 candidates
Primary block: the F2 >= 0.95 selection. Supplementary block: the F2 strict >= 0.98 point.
Held-out is primary, and tune is reported for split consistency. 2,000-rep paired
conversation bootstrap on held-out.

Run: .venv/Scripts/python.exe 23_03_f3_validation_ablations.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from revised_faircrs import experiment as X
from revised_faircrs import rerank

ROOT = Path(__file__).resolve().parent
F2 = ROOT / "results_revised_23" / "experiment_23_02_f2" / "selected_config.json"
OUT = ROOT / "results_revised_23" / "experiment_23_03_f3"


def ablations(ctx, cfg):
    f, al, lam, tau, init = cfg["form"], float(cfg["alpha"]), float(cfg["lam"]), float(cfg["tau_q"]), cfg["init"]
    S, G = ctx.S, ctx.G
    return {
        "N_FULL": (lambda: rerank.DeficitController(S, f, al, lam), tau, "R0", init),
        "N1_eligibility_only": (lambda: rerank.DeficitController(S, f, al, 0.0), tau, "R0", init),
        "N2_no_category": (lambda: rerank.DeficitController(G, f, al, lam), tau, "R0", init),
        "N3_no_KG": (lambda: rerank.DeficitController(S, f, al, lam), tau, "soft", init),
        "N4_no_history": (lambda: rerank.DeficitController(S, f, al, lam, history=False), tau, "R0", init),
        "N5_no_gate": (lambda: rerank.DeficitController(S, f, al, lam), 0.0, "R0", init),
    }


def block(ctx, cfg, label):
    rows, held = [], {"A0": ctx.base["heldout"]}
    for split in ("tune", "heldout"):
        rows.append({"block": label, "system": "N0_KGSF", "split": split, **X.flat(ctx.base[split])})
        for name, (fac, tau, qk, init) in ablations(ctx, cfg).items():
            ev = ctx.run(split, fac, tau, qk, init)
            rows.append({"block": label, "system": name, "split": split, "tau_q_used": tau, "qkey": qk, **X.flat(ev)})
            if split == "heldout":
                held[name] = ev
    df = pd.DataFrame(rows)
    ci = ctx.bootstrap("heldout", {k: v["_lists"] for k, v in held.items()})
    bt = X.bootstrap_table(ci, held).assign(block=label)
    n1 = held["N1_eligibility_only"]["_lists"]
    n4 = held["N4_no_history"]["_lists"]
    equiv = all(np.array_equal(a, b) for a, b in zip(n1, n4))
    return df, bt, equiv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    sel = json.loads(F2.read_text(encoding="utf-8"))
    strict = sel["strict_0_98_point_tune"]
    ctx = X.Context()
    d1, b1, e1 = block(ctx, sel, "primary_F2_0.95")
    blocks = [(d1, b1, e1)]
    if strict:
        blocks.append(block(ctx, strict, "supplementary_F2_0.98"))
    df = pd.concat([b[0] for b in blocks], ignore_index=True)
    bt = pd.concat([b[1] for b in blocks], ignore_index=True)
    a.out.mkdir(parents=True)
    df.to_csv(a.out / "ablation_tune_and_heldout.csv", index=False)
    bt.to_csv(a.out / "heldout_bootstrap_ci.csv", index=False)
    X.write_manifest(a.out, "23.03_F3_controlled_mechanism_ablations", Path(__file__),
                     {"f2_selected_config": {k: sel[k] for k in ("form", "alpha", "lam", "tau_q", "init")},
                      "f2_strict_config": None if not strict else {k: strict[k] for k in ("form", "alpha", "lam", "tau_q", "init")},
                      "N4_equals_N1_heldout": {"primary": blocks[0][2], **({"strict": blocks[1][2]} if strict else {})},
                      "bootstrap": {"reps": 2000, "seed": 2302, "unit": "conversation"}})
    pd.set_option("display.width", 260, "display.max_columns", 60, "display.float_format", "{:.4f}".format)
    cols = ["block", "system", "split"] + X.REPORT_COLS
    print(df[cols].to_string(index=False))
    print(bt.to_string(index=False))
    print("N4==N1:", [b[2] for b in blocks], f"Output: {a.out}")


if __name__ == "__main__":
    main()
