#!/usr/bin/env python
"""Experiment 23.20: KG against the dialogue entities of another conversation (development run, post hoc).

Follows docs/AMENDMENT_4_OTHER_CONVERSATION_PLACEBO.md, Sections 18.2 and 18.3, designed after seeing 23.17.
The last placebo on these 707 conversations. Warm + tune validation only, the five folds of 23.10. KG and
backbone lists are read from 23.13. No held-out or test data are used.

Run:   .venv/Scripts/python.exe 23_20_other_conversation_placebo.py
Smoke: add --smoke --out <scratch folder>   (few conversations; prints checks and timing, no effects)
Check: add --check-only                     (full data; only compares the fast code with the saved KG lists)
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
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from revised_faircrs import ablation_2310 as A
from revised_faircrs import dialogue_2320 as D
from revised_faircrs import experiment as X
from revised_faircrs import kbrd_2309 as KB
from revised_faircrs import movielens_2313 as M
from revised_faircrs import rankmatched_2317 as R

E10 = importlib.import_module("23_10_kg_ablation_matched_utility")   # Tee, tex (unchanged)
E13 = importlib.import_module("23_13_kg_ablation_movielens")         # paths and seeds of 23.13
E14 = importlib.import_module("23_14_tradeoff_movielens")            # loader of the 23.13 lists
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_20_other_conversation_placebo"
ALL, KG = "all", {"ratio": M.RSKG, "fairco": M.CFKG}


class Placebo:
    """One backbone: inputs, runs and analysis."""

    def __init__(self, b, L, cfg, man, smoke, workers):
        self.b, self.L, self.cfg, self.workers, self.smoke, self.t = b, L, cfg, workers, smoke, {}
        self.selected = []
        st = self.st = E14.Tradeoff(b, L, cfg, (ALL, M.NEAR), smoke)
        if smoke:
            M.Study.execute(st, [("main", sub, s, 0) for sub in st.sets for s in (*M.ARMS, M.BB)], workers)
        else:
            st.load_arms(E13.LISTS, man["local_lists_sha256"])
        t0 = time.time()
        every = A.load_turns(b, L.S)                                       # donors and static order: all warm + tune turns, also in the smoke run
        self.dlg = D.Dialogues(every, st.fold_of, L.S.row_of)
        self.pool = R.reduced_turns(st.full, L.S)
        for t in self.pool:
            if not np.allclose(D.kappa_of(self.dlg.rank[self.dlg.at[t.sid], t.rows]), t.kappa, rtol=0, atol=1e-12):
                raise RuntimeError("kappa from the turn's own entities differs from the saved kappa")
        self.min_donors = min(len(self.dlg.donors(i)) for i in range(len(every)))
        if self.min_donors < D.MIN_DONORS:
            raise RuntimeError("a turn has too few donors")
        self.static = D.static_orders(self.dlg, self.pool)
        self.t["inputs"] = time.time() - t0

    def run(self, check_only=False):
        st, subs, seeds, t0 = self.st, list(self.st.sets), self.cfg["seeds"], time.time()
        grid = M.grid(M.RSKG, self.cfg)
        self.kg = {(sub, k): {r: st.pick("main", sub, KG[k], 0, r) for r in M.R_ALL} for sub in subs for k in D.KINDS}
        self.kg_selected, st.selected = st.selected, []
        v0 = {sub: st.V["main", sub, M.BB, 0] for sub in subs}
        with Pool(self.workers, D.init_grid, (self.b, st.S, st.S3, self.pool, self.dlg, self.static, st.sets, grid, v0, self.kg, M.R_ALL)) as pool:
            n = 0
            for (_, sub, kind, _, _), V, L in pool.imap_unordered(D.grid_task, [("KG", s, k, 0, None) for s in subs for k in D.KINDS]):
                key = ("main", sub, KG[kind], 0)
                if not np.allclose(V, st.V[key], rtol=0, atol=1e-9) or not all(np.array_equal(a, b) for a, b in zip(L, st.L[key])):
                    raise RuntimeError(f"fast code differs from the saved KG lists: {self.b} {sub} {kind}")
                n += sum(l.shape[0] * l.shape[1] for l in L)
            self.t["check"] = time.time() - t0
            print(f"{self.b}: fast code equals the reference on {n} KG lists, min donors {self.min_donors}, {self.t['check']:.0f} s", flush=True)
            if check_only:
                return
            t1 = time.time()
            tasks = [(a, s, k, seed, j) for s in subs for k in D.KINDS for seed in seeds for a in D.ARMS for j in (range(A.N_FOLDS) if a == D.STATIC else (None,))]
            self.res = {t: (V, o) for t, V, o in pool.imap_unordered(D.grid_task, tasks)}
            self.passes = len(tasks) * len(grid)
            self.t["grid"] = time.time() - t1
            t1 = time.time()
            self.stats = np.stack([z for _, z in sorted(pool.imap_unordered(D.stats_task, seeds), key=lambda q: q[0])], axis=1)     # arm x seed x turn x stat
            self.t["stats"] = time.time() - t1
        t1 = time.time()
        jobs = [self.job(sub, r) for sub in subs for r in M.R_ALL]
        self.selected += [dict(d) for d in self.kg_selected]
        with Pool(min(self.workers, len(jobs)), D.init_analysis, (D.light(st), KG, E13.SEED_BOOT, E13.SEED_RESAMPLE, self.L.margin)) as pool:
            self.ana = pool.map(D.analysis_task, jobs, chunksize=1)
        self.t["analysis"] = time.time() - t1

    def job(self, sub, r):
        """Displayed rows of every system for one set of turns and one r, plus the placebos at KG's own settings."""
        st, grid, at_kg = self.st, M.grid(M.RSKG, self.cfg), {}
        rows, fb = st.select_all("main", sub, r, M.ARMS)
        for kind, c in D.KINDS.items():
            for arm in D.ARMS:
                for seed in self.cfg["seeds"]:
                    name, parts = f"{c} + {arm}#{seed}", []
                    for j in range(A.N_FOLDS):
                        parts.append(self.res[arm, sub, kind, seed, j if arm == D.STATIC else None][1][r, j])
                        i = parts[-1][0]
                        self.selected.append({"backbone": self.b, "analysis": "main", "turns": sub, "r": r, "system": f"{c} + {arm}", "seed": seed, "fold": j, "omega": np.nan if i is None else grid[i][0],
                                              "strength": 0.0 if i is None else grid[i][1], "fallback_backbone": i is None, "strength_at_edge": i is not None and grid[i][1] in (self.cfg["lams"][0], self.cfg["lams"][-1])})
                    rows[name], fb[name] = np.concatenate([p[1] for p in parts]), sum(p[0] is None for p in parts)
                    at_kg[name] = np.concatenate([p[2] for p in parts])
        return sub, r, rows, fb, at_kg

    def input_table(self):
        """Statistics 1-4 and 6 of Section 18.3."""
        out = []
        kg = np.array([[D.turn_stats(t, t.kappa, None) for t in self.pool]])
        for sub, sets in self.st.sets.items():
            idx = np.array([i for f in sets for i in f])
            for name, Z in (("KG", kg), *zip(D.ARMS, self.stats)):
                q = D.summarise_stats(Z, idx)
                if name == "KG":
                    q = {k: v if k.startswith(("share_zero", "mean_kappa", "kappa_rank")) else np.nan for k, v in q.items()}
                out.append({"backbone": self.b, "turns": sub, "kappa": name, **q})
        return out

    def settings(self):
        """Per-fold values of every setting; for the static arm the evaluation fold of its own held-out fold."""
        per, tune = [], []
        S, S3, grid = self.st.S, self.st.S3, np.array(M.grid(M.RSKG, self.cfg))
        keep = ["F_n5", "covered_n5", "F_n3", "covered_n3", *M.UT]
        for (arm, sub, kind, seed, held), (V, _) in self.res.items():
            head = {"backbone": self.b, "turns": sub, "system": f"{D.KINDS[kind]} + {arm}", "seed": seed, "omega": grid[:, 0], "strength": grid[:, 1]}
            for j in range(A.N_FOLDS) if held is None else (held,):
                m = A.summarize(V[:, j], S, S3)
                per.append(pd.DataFrame({**head, "fold": j, **{k: m[k] for k in keep}}))
            if held is not None:
                m = A.summarize(V[:, [k for k in range(A.N_FOLDS) if k != held]].sum(axis=1), S, S3)
                tune.append(pd.DataFrame({**head, "held_out_fold": held, **{k: m[k] for k in keep}}))
        return pd.concat(per, ignore_index=True), pd.concat(tune, ignore_index=True)


def reproduce(p):
    """KG, no-KG and backbone values must equal the saved 23.13 table."""
    s = pd.read_csv(E13.OUT / "main_table.csv", float_precision="round_trip")
    s = s[(s.backbone == p.b) & s.turns.isin(list(p.st.sets)) & s.system.isin([*M.ARMS, M.BB])]
    return M.same_values(pd.concat([a[1] for a in p.ana]), s, ["turns", "r", "system"], ["F_n5", *M.UT, "covered_n5", "fallback_folds"], "23.13 main table", 1e-9)


def readings(C, margin):
    """Holm over the four contrasts per placebo, r and set of turns; the fixed reading; Recall@10 separately."""
    out = []
    for arm in D.ARMS:
        for sub in (ALL, M.NEAR):
            for r in M.R_ALL:
                rows = [C[(C.placebo == arm) & (C.backbone == b) & (C.turns == (sub if b == "KBRD" else ALL)) & (C.r == r) & (C.controller == c)].iloc[0].to_dict() for c in D.KINDS.values() for b in A.BACKBONES]
                for q, p in zip(rows, A.holm([q["p_raw"] for q in rows])):
                    q["p_holm"] = p
                    lab = (D.S_DEP, D.S_NOT) if arm == D.STATIC else (D.R_DEP, D.R_NOT)
                    q.update({"analysis": sub, "status": "primary" if (arm, sub, r) == (D.VALUE, ALL, M.R_PRIMARY) else "secondary", "informative": q["display_change"] >= R.WEAK_DISPLAY_CHANGE,
                              "interval_includes_0": q["d_F_n5_lo"] <= 0 <= q["d_F_n5_hi"], "reading": D.reading(q, q["display_change"], margin, lab), "recall_condition_met": q["d_Recall@10_lo"] > -A.RECALL_MARGIN})
                    out.append(q)
    d = pd.DataFrame(out)
    front = ["placebo", "analysis", "status", "r", "controller", "backbone", "reading", "informative", "interval_includes_0", "recall_condition_met", "p_holm"]
    return d[front + [c for c in d.columns if c not in front]]


def gate(Q):
    """Dialogue evidence may be claimed only if KG beats the value-matched and the static arm, on KBRD in both versions."""
    out, q = [], Q[Q.r == M.R_PRIMARY].set_index(["placebo", "analysis", "controller", "backbone"]).reading
    for c in D.KINDS.values():
        for b in A.BACKBONES:
            v = {(arm, sub): q[arm, sub, c, b] for arm in (D.VALUE, D.STATIC) for sub in ((ALL, M.NEAR) if b == "KBRD" else (ALL,))}
            out.append({"controller": c, "backbone": b, **{f"{arm} | {sub}": x for (arm, sub), x in v.items()}, "dialogue_evidence_may_be_claimed": all(x in (D.R_DEP, D.S_DEP) for x in v.values())})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    t0, info, L = time.time(), D.amendment_info(), M.load_labels("new")
    cfg, man = M.config("new", a.smoke), json.loads((E13.OUT / "experiment_manifest.json").read_text(encoding="utf-8"))
    if man["smoke"] or man["label_file_sha256"] != L.sha256 or tuple(man["config"]["lams"]) != M.LAMS or tuple(man["config"]["omegas"]) != A.OMEGAS:
        raise ValueError("the 23.13 run used another configuration")
    if a.check_only:
        for b in A.BACKBONES:
            Placebo(b, L, cfg, man, False, a.workers).run(check_only=True)
        return
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    if a.smoke and a.out == OUT:
        raise ValueError("--smoke needs its own --out")
    a.out.mkdir(parents=True)
    sys.stdout = tee = E10.Tee(a.out / "console_output.log")
    print("amendment", info, "\nEXPLORATORY development run, designed after seeing 23.17, last placebo on these conversations; margin:", L.margin)
    studies, per, tune = [], [], []
    for b in A.BACKBONES:
        p = Placebo(b, L, cfg, man, a.smoke, a.workers)
        p.run()
        for q, s in zip((per, tune), p.settings()):
            q.append(s)
        p.res = None
        print(f"{b}: turns {len(p.st.full)}, passes {p.passes}, seconds", {k: round(v) for k, v in p.t.items()}, flush=True)
        if not a.smoke:
            print(f"{b}: rows equal to the saved 23.13 table: {reproduce(p)}", flush=True)
        p.st.V, p.st.L = {}, {}
        studies.append(p)
    Q = readings(pd.DataFrame([c for p in studies for x in p.ana for c in x[0]]), L.margin)
    cat = lambda i: pd.concat([x[i] for p in studies for x in p.ana], ignore_index=True)
    sel = pd.DataFrame([d for p in studies for d in p.selected])
    KGS = [*KG.values()]
    w = sel[sel.system.isin(KGS) | sel.system.str.contains("other-dialogue|static")]
    params = w.groupby(["backbone", "turns", "r", "system"], sort=False).agg(folds_and_seeds=("fold", "size"), fallback=("fallback_backbone", "mean"), lambda_median=("strength", "median"), lambda_min=("strength", "min"), lambda_max=("strength", "max"),
                                                                            omega_mean=("omega", "mean"), **{f"omega_{o:g}": ("omega", lambda v, o=o: (v == o).mean()) for o in A.OMEGAS}, at_edge=("strength_at_edge", "mean")).reset_index()
    files = {"primary_contrasts": Q[Q.status == "primary"], "secondary_contrasts": Q[Q.status != "primary"], "dialogue_gate": gate(Q), "placebo_inputs": pd.DataFrame([r for p in studies for r in p.input_table()]), "selected_parameters": params,
             "selected_settings": sel, "main_table": cat(1), "main_table_by_fold": cat(2), "placebo_by_seed": cat(3), "all_settings_by_fold": pd.concat(per, ignore_index=True), "static_tuning_settings": pd.concat(tune, ignore_index=True)}
    for k, v in files.items():
        v.to_csv(a.out / f"{k}.csv", index=False)
    q = Q[(Q.r == M.R_PRIMARY) & (Q.analysis == ALL)]
    (a.out / "tables.tex").write_text(E10.tex(q, {"placebo": "Placebo", "backbone": "Backbone", "controller": "Controller", "F_x_n5": "$F$ KG", "F_y_n5": "$F$ placebo", "d_F_n5": r"$\Delta F$", "d_F_n5_lo": "low", "d_F_n5_hi": "high", "p_holm": "$p$ Holm",
                                      "display_change": "Display change", "d_Recall@10": r"$\Delta$R@10", "d_Recall@10_lo": "low", "d_Recall@10_hi": "high"},
                                      "KG minus the other-conversation and static placebos at $r=.97$ (exploratory, post hoc, development data).", "tab:2320"), encoding="utf-8")
    if a.smoke:
        print("smoke run finished, rows:", {k: len(v) for k, v in files.items()})
    else:
        pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 400, "display.float_format", "{:.4f}".format)
        keep = ["placebo", "analysis", "r", "backbone", "controller", "reading", "informative", "interval_includes_0", "F_x_n5", "F_y_n5", "d_F_n5", "d_F_n5_lo", "d_F_n5_hi", "p_holm", "display_change", "d_Recall@10", "d_Recall@10_lo", "d_Recall@10_hi", "recall_condition_met"]
        for k in ("primary_contrasts", "secondary_contrasts"):
            print(f"\n{k.upper()}\n", files[k][keep].to_string(index=False))
        for k in ("dialogue_gate", "placebo_inputs", "selected_parameters"):
            print(f"\n{k.upper()}\n", files[k].to_string(index=False))
    X.write_manifest(a.out, "23.20_other_conversation_placebo", Path(__file__), {
        "amendment": info, "exploratory": True, "designed_after_seeing": ["23.13", "23.14", "23.13b", "23.17", "23.18"], "last_placebo_on_these_conversations": True, "smoke": a.smoke, "labels": "new", "label_file_sha256": L.sha256,
        "split_scored": "validation warm + tune only", "heldout_used": False, "test_loaded": False, "config": {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()}, "entity_bins": "0, 1, 2, 3, 4, 5, 6+",
        "min_donors": {p.b: p.min_donors for p in studies}, "generators": "default_rng([seed, b, source_record_index, 3 donor | 4 value ties | 5 static ties])", "folds": A.N_FOLDS, "fold_seed": A.FOLD_SEED, "bootstrap_seed": E13.SEED_BOOT,
        "placebo_seed_resampling_seed": E13.SEED_RESAMPLE, "retention": list(M.R_ALL), "F_margin": L.margin, "recall_margin": A.RECALL_MARGIN, "manifest_23_13_sha256": X.sha256(E13.OUT / "experiment_manifest.json"),
        "lists_from_23_13": man["local_lists_sha256"], "kbrd_inputs_sha256": {k: X.sha256(v) for k, v in KB.KBRD_PATHS.items()}, "dialogue_inputs_sha256": {f: X.sha256(ROOT / "data/dataset/redial/nltk" / f) for f in ("valid_data.json", "entity2id.json")},
        "workers": a.workers, "passes": {p.b: p.passes for p in studies}, "deviations": ["third start: two earlier full runs on 2026-12-30 (11:38 and 12:12) were cut off by crashes of the computer; no contrast was printed or saved in them; restarted from the beginning with the same analysis code and fewer workers; logs in experiment_23_20_interrupted_attempts"], "runtime_s": round(time.time() - t0, 1)})
    print(f"runtime {time.time() - t0:.0f} s, output {a.out}")
    tee.flush()


if __name__ == "__main__":
    main()
