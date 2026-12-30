#!/usr/bin/env python
"""Experiment 23.17: KG against a placebo matched on backbone rank (development run, post hoc).

Follows docs/AMENDMENT_3_RANK_MATCHED_PLACEBO.md, Section 17.2, designed after seeing 23.13. Warm + tune
validation only, the five folds of 23.10. KG and backbone lists are read from 23.13. No held-out or test
data are loaded.

Run:   .venv/Scripts/python.exe 23_17_rank_matched_placebo.py
Smoke: add --smoke --out <scratch folder>   (few conversations; prints checks and timing, no effects)
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from revised_faircrs import ablation_2310 as A
from revised_faircrs import experiment as X
from revised_faircrs import kbrd_2309 as KB
from revised_faircrs import movielens_2313 as M
from revised_faircrs import rankmatched_2317 as R

E10 = importlib.import_module("23_10_kg_ablation_matched_utility")   # Tee, tex (unchanged)
E13 = importlib.import_module("23_13_kg_ablation_movielens")         # paths and seeds of 23.13
E14 = importlib.import_module("23_14_tradeoff_movielens")            # loader of the 23.13 lists
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_17_rank_matched_placebo"
CHECK = ROOT / "results_revised_23" / "experiment_23_13b_kappa_rank_check" / "kappa_rank_check.csv"
ALL = "all"


class RankMatched(E14.Tradeoff):
    def run(self):
        self.out = {k: [] for k in ("tables", "by_fold", "contrasts", "seeds", "change", "corr")}
        self.pool = R.reduced_turns(self.full, self.S)
        for sub in self.sets:
            self.placebo_inputs(sub)
            for r in M.R_ALL:
                self.analyse(sub, r)

    def analyse(self, sub, r):
        rows, fb = self.select_all("main", sub, r, M.ARMS)
        for _, rm in R.FAMILY.values():
            for seed in self.cfg["seeds"]:
                p = self.pick("main", sub, rm, seed, r)
                rows[f"{rm}#{seed}"], fb[f"{rm}#{seed}"] = self.rows("main", sub, rm, seed, p), sum(i is None for i in p)
        turns, head = self.turns(sub), {"backbone": self.b, "turns": sub, "r": r}
        gb = M.Boot(turns, self.as_lists(rows), [self.S, self.S3], self.cfg["reps"], E13.SEED_BOOT)
        pooled, folds, runs = self.tables(head, turns, rows, fb, gb)
        self.out["tables"].append(pooled); self.out["by_fold"].append(folds)
        self.out["seeds"].append(runs[runs.name.str.contains("#")])
        for c, (kg, rm) in R.FAMILY.items():
            ys = [f"{rm}#{s}" for s in self.cfg["seeds"]]
            q = gb.group_contrast(kg, ys, E13.SEED_RESAMPLE)
            self.out["contrasts"].append(M.add_labels({**head, "controller": c, "contrast": f"{kg} - {rm}", "x": kg, "y": rm, "fallback_folds_x": fb[kg], "fallback_folds_y": float(np.mean([fb[k] for k in ys])),
                                                       **q, "display_change": self.display_change(sub, r, kg, rm, rows)}, self.lab.margin))

    def display_change(self, sub, r, kg, rm, rows):
        """Section 7: placebo run at KG's own settings, averaged over seeds."""
        q = pd.DataFrame([d for d in self.selected if d["system"] == kg and d["turns"] == sub and d["r"] == r]).sort_values("fold")
        gr = M.grid(kg, self.cfg)
        picks = [None if f else gr.index((o, l)) for f, o, l in zip(q.fallback_backbone, q.omega, q.strength)]
        turns = self.turns(sub)
        return float(np.mean([A.display_change(turns, list(self.cat[rows[kg]]), list(self.cat[self.rows("main", sub, rm, s, picks)]), self.S) for s in self.cfg["seeds"]]))

    def placebo_inputs(self, sub):
        """Share of kappa values changed and remaining link to the backbone rank, on the inputs."""
        P, head = [self.pool[i] for f in self.sets[sub] for i in f], {"backbone": self.b, "turns": sub}
        lev = np.concatenate([t.lev[t.comp] for t in P])
        def add_corr(name, C):
            with np.errstate(all="ignore"):
                self.out["corr"].append({**head, "kappa": name, "turns_used": int(np.isfinite(C[0, :, 0]).sum()), "turns_used_within": int(np.isfinite(C[0, :, 1]).sum()), "spearman_total": np.nanmean(C[:, :, 0]),
                                         "within_level_and_bin": np.nanmean(C[:, :, 1]), "within_sd_over_seeds": np.nanstd(np.nanmean(C[:, :, 1], axis=1), ddof=1) if len(C) > 1 else np.nan})
        add_corr("KG", np.array([[R.rank_correlations(t, t.kappa) for t in P]]))
        for name, fn in (("KG-shuffled (23.13)", lambda t, s: A.shuffled_kappa(t, s, self.b)), ("KG-rank-matched", lambda t, s: R.rank_matched_kappa(t, s, self.b))):
            acc, turn, C = [], [], []
            for s in self.cfg["seeds"]:
                K = [fn(t, s) for t in P]
                ch = [(k != t.kappa)[t.comp] for k, t in zip(K, P)]
                cg = np.concatenate(ch)
                acc.append([cg[lev == p].mean() for p in range(3)] + [cg.mean()])
                turn.append(np.mean([v.any() for v in ch]))
                C.append([R.rank_correlations(t, k) for t, k in zip(P, K)])
            self.out["change"].append({**head, "placebo": name, **{f"candidates_changed_{k}": v for k, v in zip(("L1", "L2", "L3", "all"), np.mean(acc, axis=0))}, "turns_changed": np.mean(turn)})
            add_corr(name, np.array(C))


def reproduce(st):
    """KG, no-KG and backbone values must equal the saved 23.13 table; the inputs must equal 23.13b and 23.13."""
    rt, b, n = {"float_precision": "round_trip"}, st.b, {}
    s = pd.read_csv(E13.OUT / "main_table.csv", **rt)
    s = s[(s.backbone == b) & s.turns.isin(list(st.sets)) & s.system.isin([*M.ARMS, M.BB])]
    n["23.13 table rows"] = M.same_values(pd.concat(st.out["tables"]), s, ["turns", "r", "system"], ["F_n5", *M.UT, "covered_n5", "fallback_folds"], "23.13 main table", 1e-9)
    c, k = pd.DataFrame(st.out["corr"]), pd.read_csv(CHECK, **rt).set_index("backbone").loc[b]
    q = c[(c.turns == ALL) & (c.kappa == "KG")].iloc[0]
    if q.turns_used != k.turns or abs(q.spearman_total - k.spearman_kappa_rank) > 1e-9:
        raise RuntimeError("correlation of KG differs from 23.13b")
    p, d = pd.read_csv(E13.OUT / "placebo_change_rates.csv", **rt), pd.DataFrame(st.out["change"])
    p = p[(p.backbone == b) & (p.placebo == M.RSSH)].iloc[0]
    q = d[(d.turns == ALL) & d.placebo.str.contains("23.13")].iloc[0]
    if not all(abs(p[x] - q[x]) < 1e-9 for x in ("candidates_changed_L1", "candidates_changed_L2", "candidates_changed_L3", "candidates_changed_all", "turns_changed")):
        raise RuntimeError("change rates of the 23.13 placebo differ")
    return {**n, "23.13b correlation": "equal", "23.13 change rates": "equal"}


def readings(C, margin):
    """Holm over the four contrasts per r and set of turns, then the fixed reading; Recall@10 separately."""
    out = []
    for sub in (ALL, M.NEAR):
        for r in M.R_ALL:
            rows = [C[(C.backbone == b) & (C.turns == (sub if b == "KBRD" else ALL)) & (C.r == r) & (C.controller == c)].iloc[0].to_dict() for c in R.FAMILY for b in A.BACKBONES]
            for q, p in zip(rows, A.holm([q["p_raw"] for q in rows])):
                q["p_holm"] = p
                q.update({"analysis": sub, "status": "primary" if (sub, r) == (ALL, M.R_PRIMARY) else "secondary", "informative": q["display_change"] >= R.WEAK_DISPLAY_CHANGE,
                          "interval_includes_0": q["d_F_n5_lo"] <= 0 <= q["d_F_n5_hi"], "reading": R.reading(q, q["display_change"], margin), "recall_condition_met": q["d_Recall@10_lo"] > -A.RECALL_MARGIN})
                out.append(q)
    d = pd.DataFrame(out)
    front = ["analysis", "status", "r", "controller", "backbone", "reading", "informative", "interval_includes_0", "recall_condition_met", "p_holm"]
    return d[front + [c for c in d.columns if c not in front]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    if a.smoke and a.out == OUT:
        raise ValueError("--smoke needs its own --out")
    t0, info, L = time.time(), R.amendment_info(), M.load_labels("new")
    cfg, man = M.config("new", a.smoke), json.loads((E13.OUT / "experiment_manifest.json").read_text(encoding="utf-8"))
    if man["smoke"] or man["label_file_sha256"] != L.sha256 or tuple(man["config"]["lams"]) != M.LAMS or tuple(man["config"]["omegas"]) != A.OMEGAS:
        raise ValueError("the 23.13 run used another configuration")
    a.out.mkdir(parents=True)
    sys.stdout = tee = E10.Tee(a.out / "console_output.log")
    print("amendment", info, "\nEXPLORATORY development run, designed after seeing 23.13; margin:", L.margin)
    studies = []
    for b in A.BACKBONES:
        st = RankMatched(b, L, cfg, (ALL, M.NEAR), a.smoke)
        if a.smoke:
            M.Study.execute(st, [("main", sub, s, 0) for sub in st.sets for s in (*M.ARMS, M.BB)], a.workers)
        else:
            st.load_arms(E13.LISTS, man["local_lists_sha256"])
        R.execute(st, [("main", sub, rm, k) for sub in st.sets for _, rm in R.FAMILY.values() for k in cfg["seeds"]], a.workers)
        t1 = time.time()
        st.run()
        print(f"{b}: turns {len(st.full)}, targets {st.counts}, passes {st.passes}, grid {st.t_run:.0f} s, analysis {time.time() - t1:.0f} s", flush=True)
        if not a.smoke:
            print(f"{b} checks against saved files:", reproduce(st), flush=True)
        studies.append(st)
    flat = lambda k: pd.DataFrame([r for st in studies for r in st.out[k]])
    cat = lambda k: pd.concat([x for st in studies for x in st.out[k]], ignore_index=True)
    D = readings(flat("contrasts"), L.margin)
    per_fold = pd.concat([st.settings()[0] for st in studies], ignore_index=True)
    files = {"primary_contrasts": D[D.status == "primary"], "secondary_contrasts": D[D.status != "primary"], "placebo_change_rates": flat("change"), "kappa_rank_correlation": flat("corr"),
             "main_table": cat("tables"), "main_table_by_fold": cat("by_fold"), "placebo_by_seed": cat("seeds"), "all_settings_by_fold": per_fold[per_fold.system.isin([RM for _, RM in R.FAMILY.values()])],
             "selected_settings": pd.DataFrame([r for st in studies for r in st.selected])}
    for k, v in files.items():
        v.to_csv(a.out / f"{k}.csv", index=False)
    (a.out / "tables.tex").write_text(
        E10.tex(files["primary_contrasts"], {"backbone": "Backbone", "controller": "Controller", "F_x_n5": "$F$ KG", "F_y_n5": "$F$ placebo", "d_F_n5": r"$\Delta F$", "d_F_n5_lo": "low", "d_F_n5_hi": "high", "p_holm": "$p$ Holm",
                "display_change": "Display change", "d_Recall@10": r"$\Delta$R@10", "d_Recall@10_lo": "low", "d_Recall@10_hi": "high"},
                "KG minus the rank-matched placebo at $r=.97$ (exploratory, post hoc, development data).", "tab:2317prim"), encoding="utf-8")
    if a.smoke:
        print("smoke run finished, rows:", {k: len(v) for k, v in files.items()})
    else:
        pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 400, "display.float_format", "{:.4f}".format)
        keep = ["analysis", "r", "backbone", "controller", "reading", "informative", "interval_includes_0", "F_x_n5", "F_y_n5", "shared_n5", "d_F_n5", "d_F_n5_lo", "d_F_n5_hi", "p_raw", "p_holm", "display_change", "d_Recall@10", "d_Recall@10_lo", "d_Recall@10_hi", "recall_condition_met", "label_Recall"]
        for k in ("primary_contrasts", "secondary_contrasts"):
            print(f"\n{k.upper()}\n", files[k][keep].to_string(index=False))
        for k in ("placebo_change_rates", "kappa_rank_correlation"):
            print(f"\n{k.upper()}\n", files[k].to_string(index=False))
    X.write_manifest(a.out, "23.17_rank_matched_placebo", Path(__file__), {
        "amendment": info, "exploratory": True, "designed_after_seeing": ["23.13", "23.14", "23.13b"], "smoke": a.smoke, "labels": "new", "label_file_sha256": L.sha256, "split_scored": "validation warm + tune only",
        "heldout_loaded": False, "test_loaded": False, "config": {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()}, "rank_bins_upper": list(R.BIN_EDGES), "placebo_generator": "default_rng([seed, b, source_record_index, 2])",
        "folds": A.N_FOLDS, "fold_seed": A.FOLD_SEED, "bootstrap_seed": E13.SEED_BOOT, "placebo_seed_resampling_seed": E13.SEED_RESAMPLE, "retention": list(M.R_ALL), "F_margin": L.margin, "recall_margin": A.RECALL_MARGIN,
        "manifest_23_13_sha256": X.sha256(E13.OUT / "experiment_manifest.json"), "lists_from_23_13": man["local_lists_sha256"], "kbrd_inputs_sha256": {k: X.sha256(v) for k, v in KB.KBRD_PATHS.items()},
        "workers": a.workers, "passes": {st.b: st.passes for st in studies}, "deviations": [], "runtime_s": round(time.time() - t0, 1)})
    print(f"runtime {time.time() - t0:.0f} s, output {a.out}")
    tee.flush()


if __name__ == "__main__":
    main()
