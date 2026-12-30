#!/usr/bin/env python
"""Experiment 23.23: does the KG gain depend on movies already mentioned? (development run, post hoc)

Follows docs/AMENDMENT_5_REPEATED_MOVIES.md, designed after seeing 23.20. A validity check, not a new placebo.
Warm + tune validation only, the five folds of 23.10, r = .97. No held-out or test data are used.

Run:   .venv/Scripts/python.exe 23_23_repeated_movies.py
Smoke: add --smoke --out <scratch folder>   (few conversations; prints checks and timing, no effects)
Check: add --check-only                     (full data; only the comparisons with saved lists, scores and values)
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import copy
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
from revised_faircrs import repeated_2323 as P

E10 = importlib.import_module("23_10_kg_ablation_matched_utility")   # Tee, tex (unchanged)
E13 = importlib.import_module("23_13_kg_ablation_movielens")         # paths and seeds of 23.13
E14 = importlib.import_module("23_14_tradeoff_movielens")            # loader of the 23.13 lists
E20 = importlib.import_module("23_20_other_conversation_placebo")    # path of the 23.20 results
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_23_repeated_movies"
ALL, r97, SYSTEMS = "all", M.R_PRIMARY, (M.BB, *M.ARMS)


class Check:
    """One backbone: the original pools (part 1) and the pools after removal (part 2)."""

    def __init__(self, b, L, cfg, man, smoke, workers):
        t0 = time.time()
        self.b, self.L, self.cfg, self.workers, self.smoke, self.selected = b, L, cfg, workers, smoke, []
        st = self.st = E14.Tradeoff(b, L, cfg, (ALL, M.NEAR), smoke)
        if smoke:
            M.Study.execute(st, [("main", sub, s, 0) for sub in st.sets for s in SYSTEMS], workers)
        else:
            st.load_arms(E13.LISTS, man["local_lists_sha256"])
        every = A.load_turns(b, L.S)                                              # donors come from all warm + tune turns, also in the smoke run
        self.dlg = D.Dialogues(every, st.fold_of, L.S.row_of)
        self.named, self.typed = P.load_mentions(st.full, L.S)
        scores, rank = P.load_scores(b, st.full, L.S), [self.dlg.rank[self.dlg.at[t.sid]] for t in st.full]
        none = np.zeros(len(L.catalog), bool)
        for t, s, k in zip(st.full, scores, rank):                                # without removal: the frozen pool
            q = P.remove_mentioned(t, s, none, k, L.S)
            if not np.array_equal(q.ids, t.ids) or not np.array_equal(q.score, t.score) or not np.allclose(D.kappa_of(k[q.rows]), t.kappa, rtol=0, atol=1e-12) or len(q.ids) != P.POOL:
                raise RuntimeError("the pool rebuilt without removal differs from the frozen pool")
        self.new = copy.copy(st)
        self.new.full = [P.remove_mentioned(t, s, m, k, L.S) for t, s, m, k in zip(st.full, scores, self.named, rank)]
        self.new.V, self.new.L, self.new.selected = {}, {}, []
        self.pool, self.pool_new = R.reduced_turns(st.full, L.S), R.reduced_turns(self.new.full, L.S)
        print(f"{b}: {len(st.full)} pools rebuilt without removal equal the frozen pools; inputs {time.time() - t0:.0f} s", flush=True)

    def counts(self):
        """Effect of the removal on pools and targets, per set of turns."""
        out = []
        for sub in self.st.sets:
            idx = [i for f in self.st.sets[sub] for i in f]
            gone = np.array([self.named[i][self.st.full[i].rows].sum() for i in idx])
            size = np.array([len(self.new.full[i].rows) for i in idx])
            old, new = (np.array([len(s.full[i].targets) for i in idx]) for s in (self.st, self.new))
            out.append({"backbone": self.b, "turns": sub, "n_turns": len(idx), "turns_with_removed_candidates": int((gone > 0).sum()), "candidates_removed": int(gone.sum()), "max_removed_per_turn": int(gone.max()),
                        "pools_below_500_after_refill": int((size < P.POOL).sum()), "smallest_pool": int(size.min()), "comparable_cell_candidates_before": np.mean([self.pool[i].comp.sum() for i in idx]),
                        "comparable_cell_candidates_after": np.mean([self.pool_new[i].comp.sum() for i in idx]), "targets": int(old.sum()), "targets_mentioned": int((old - new).sum()),
                        "turns_with_mentioned_target": int((old > new).sum()), "turns_without_scored_target": int((new == 0).sum())})
        return out

    # ------------------------------------------------------------------ part 1
    def check_saved(self):
        """The fast code must give the saved lists of 23.13 for every system and setting."""
        st, n = self.st, 0
        with Pool(self.workers, P.init_arms, (st.S, st.S3, self.pool, st.sets, self.cfg)) as pool:
            for (sub, s), V, L in pool.imap_unordered(P.arm_task, [(sub, s) for sub in st.sets for s in SYSTEMS]):
                key = "main", sub, s, 0
                if not np.allclose(V, st.V[key], rtol=0, atol=1e-9) or not all(np.array_equal(x, y) for x, y in zip(L, st.L[key])):
                    raise RuntimeError(f"fast code differs from the saved lists: {self.b} {sub} {s}")
                n += len(V)
        print(f"{self.b}: {n} settings equal the saved 23.13 lists", flush=True)

    def placebo_lists(self):
        """Displayed rows of the 23.20 placebo at r = .97: {(sub, kind): {seed: rows}}."""
        st = self.st
        if self.smoke:                                                            # no saved settings for a subset: use one fixed setting, only to test the code
            tasks = [(sub, k, s, [(0.5, 1.0)] * A.N_FOLDS) for sub in st.sets for k in D.KINDS for s in self.cfg["seeds"]]
            saved = None
        else:
            s0 = pd.read_csv(E20.OUT / "selected_settings.csv", float_precision="round_trip")
            s0 = s0[(s0.backbone == self.b) & (s0.r == r97)]
            if s0[s0.system.isin(P.PLACEBO.values())].fallback_backbone.any():
                raise RuntimeError("a saved placebo setting falls back to the backbone")
            at = s0.set_index(["turns", "system", "seed", "fold"])[["omega", "strength"]]
            tasks = [(sub, k, s, [tuple(at.loc[(sub, P.PLACEBO[k], s, j)]) for j in range(A.N_FOLDS)]) for sub in st.sets for k in D.KINDS for s in self.cfg["seeds"]]
            saved = pd.read_csv(E20.OUT / "placebo_by_seed.csv", float_precision="round_trip")
            saved = saved[(saved.backbone == self.b) & (saved.r == r97)].set_index(["turns", "name"])
        out = {}
        with Pool(self.workers, D.init_grid, (self.b, st.S, st.S3, self.pool, self.dlg, None, st.sets, None, None, None, None)) as pool:
            for (sub, k, seed, _), V, rows in pool.imap_unordered(P.rebuild_task, tasks):
                if saved is not None:
                    m, q = A.summarize(V, st.S, st.S3), saved.loc[(sub, f"{P.PLACEBO[k]}#{seed}")]
                    if any(abs(m[c][0] - q[c]) > 1e-9 for c in ("F_n5", "F_n3", *M.UT)):
                        raise RuntimeError(f"rebuilt placebo differs from 23.20: {self.b} {sub} {k} {seed}")
                out.setdefault((sub, k), {})[seed] = rows
        print(f"{self.b}: {len(tasks)} placebo runs of 23.20 rebuilt" + ("" if saved is None else ", F, Recall, NDCG and MRR equal the saved values"), flush=True)
        return out

    def describe(self, placebo):
        st, out, S = self.st, [], self.L.S
        comp = A.comparable(S, np.arange(len(S.catalog)))
        for sub in st.sets:
            idx = [i for f in st.sets[sub] for i in f]
            nam, T = self.named[idx], [self.pool[i] for i in idx]
            row = lambda rows: {**P.describe_lists(rows, nam, comp), **P.describe_hits(T, rows, nam, S.row_of)}
            for kind, c in D.KINDS.items():
                lists = {n: st.rows("main", sub, s, 0, [0] * A.N_FOLDS if s == M.BB else st.pick("main", sub, s, 0, r97)) for n, s in (("Backbone", M.BB), ("NoKG", P.NOKG[kind]), ("KG", P.KG[kind]))}
                for n, rows in lists.items():
                    k = P.describe_kappa(T, [t.kappa for t in T], nam) if n == "KG" else {}
                    out.append({"backbone": self.b, "turns": sub, "controller": c, "system": n, **row(rows), **k})
                q = [{**row(rows), **P.describe_kappa(T, [D.placebo_kappa(D.VALUE, t, self.dlg, None, seed, self.b)[0] for t in T], nam)} for seed, rows in placebo[sub, kind].items()]
                out.append({"backbone": self.b, "turns": sub, "controller": c, "system": "Value-matched placebo", **pd.DataFrame(q).mean().to_dict()})
        return out

    # ------------------------------------------------------------------ part 2
    def rerun(self):
        t0, st, S = time.time(), self.new, self.L.S
        with Pool(self.workers, P.init_arms, (S, st.S3, self.pool_new, st.sets, self.cfg)) as pool:
            for (sub, s), V, L in pool.imap_unordered(P.arm_task, [(sub, s) for sub in st.sets for s in SYSTEMS]):
                st.V["main", sub, s, 0], st.L["main", sub, s, 0] = V, L
        n = 0
        for s, kind, i in ((M.RS, "ratio", -1), (M.RSKG, "ratio", len(M.grid(M.RSKG, self.cfg)) // 2), (M.CF, "fairco", 0), (M.CFKG, "fairco", 1)):    # reference code on the new pools
            f, (o, l) = st.sets[ALL][0], M.grid(s, self.cfg)[i]
            if not np.array_equal(np.stack(A.run_lists([self.new.full[j] for j in f], S, kind, o, l).rows), st.L["main", ALL, s, 0][0][i]):
                raise RuntimeError("fast code differs from the reference code on the new pools")
            n += 1
        kg = {(sub, k): {r97: st.pick("main", sub, P.KG[k], 0, r97)} for sub in st.sets for k in D.KINDS}
        st.selected, v0, grid = [], {sub: st.V["main", sub, M.BB, 0] for sub in st.sets}, M.grid(M.RSKG, self.cfg)
        tasks = [(D.VALUE, sub, k, seed, None) for sub in st.sets for k in D.KINDS for seed in self.cfg["seeds"]]
        with Pool(self.workers, D.init_grid, (self.b, S, st.S3, self.pool_new, self.dlg, [None] * len(self.pool_new), st.sets, grid, v0, kg, (r97,))) as pool:
            self.res = {(t[1], t[2], t[3]): (V, o) for t, V, o in pool.imap_unordered(D.grid_task, tasks)}
        self.passes = len(tasks) * len(grid) + sum(len(M.grid(s, self.cfg)) for _, s in ((sub, s) for sub in st.sets for s in M.ARMS))
        print(f"{self.b}: {self.passes} passes after removal, {n} settings equal the reference code, {time.time() - t0:.0f} s", flush=True)

    def analyse(self):
        """Contrasts, tables and leftovers after removal."""
        st, grid, C, tables, folds, runs, left = self.new, M.grid(M.RSKG, self.cfg), [], [], [], [], []
        for sub in st.sets:
            turns, idx = st.turns(sub), [i for f in st.sets[sub] for i in f]
            head = {"backbone": self.b, "turns": sub, "r": r97}
            rows, fb = st.select_all("main", sub, r97, M.ARMS)
            at_kg = {}
            for kind, seed in ((k, s) for k in D.KINDS for s in self.cfg["seeds"]):
                name, parts = f"{P.PLACEBO[kind]}#{seed}", [self.res[sub, kind, seed][1][r97, j] for j in range(A.N_FOLDS)]
                rows[name], at_kg[name], fb[name] = np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]), sum(p[0] is None for p in parts)
                for j, (i, *_) in enumerate(parts):
                    st.selected.append({"backbone": self.b, "analysis": "main", "turns": sub, "r": r97, "system": P.PLACEBO[kind], "seed": seed, "fold": j, "omega": np.nan if i is None else grid[i][0], "strength": 0.0 if i is None else grid[i][1],
                                        "fallback_backbone": i is None, "strength_at_edge": i is not None and grid[i][1] in (self.cfg["lams"][0], self.cfg["lams"][-1])})
            for name, l in rows.items():
                if np.take_along_axis(self.named[idx], l.astype(int), axis=1).any():
                    raise RuntimeError(f"a mentioned movie is displayed after removal: {name}")
                left.append({**head, "system": name.split("#")[0], "slots_with_possible_untagged_mention": np.take_along_axis(self.typed[idx], l.astype(int), axis=1).mean()})
            gb = M.Boot(turns, st.as_lists(rows), [st.S, st.S3], self.cfg["reps"], E13.SEED_BOOT)
            p, f, u = st.tables(head, turns, rows, fb, gb)
            tables.append(p); folds.append(f); runs.append(u[u.name.str.contains("#")])
            for kind, c in D.KINDS.items():
                x, ys = P.KG[kind], [k for k in rows if k.split("#")[0] == P.PLACEBO[kind]]
                ch = np.mean([A.display_change(turns, list(st.cat[rows[x]]), list(st.cat[at_kg[y]]), st.S) for y in ys])
                for y, what, q, d in ((P.NOKG[kind], "KG - NoKG", gb.group_contrast(x, P.NOKG[kind]), np.nan), (P.PLACEBO[kind], "KG - value-matched placebo", gb.group_contrast(x, ys, E13.SEED_RESAMPLE), float(ch))):
                    C.append(M.add_labels({**head, "controller": c, "comparison": what, "x": x, "y": y, **q, "display_change": d}, self.L.margin))
        left = pd.DataFrame(left).groupby(["backbone", "turns", "r", "system"], sort=False).mean().reset_index()
        return C, pd.concat(tables), pd.concat(folds), pd.concat(runs), left


def before():
    """Saved differences without removal, for display only."""
    s = pd.concat([pd.read_csv(E13.OUT / f"{f}.csv") for f in ("primary_contrasts", "secondary_contrasts")])
    s = s[(s.r == r97) & s.y.isin(P.NOKG.values())].assign(comparison="KG - NoKG")
    q = pd.concat([pd.read_csv(E20.OUT / f"{f}.csv") for f in ("primary_contrasts", "secondary_contrasts")])
    q = q[(q.r == r97) & (q.placebo == D.VALUE)].assign(comparison="KG - value-matched placebo")
    c = ["d_F_n5", "d_F_n5_lo", "d_F_n5_hi"]
    d = pd.concat([s, q])[["backbone", "turns", "controller", "comparison", *c]].drop_duplicates(["backbone", "turns", "controller", "comparison"])
    return d.rename(columns={k: f"before_{k}" for k in c})


def readings(C, margin):
    """Holm over the eight contrasts per version; the fixed reading per backbone and controller."""
    rows, reads = [], []
    for sub in (ALL, M.NEAR):
        F = C[((C.backbone == "KGSF") & (C.turns == ALL)) | ((C.backbone == "KBRD") & (C.turns == sub))].to_dict("records")
        if len(F) != 8:
            raise RuntimeError("expected eight contrasts")
        for q, p in zip(F, A.holm([q["p_raw"] for q in F])):
            q.update({"analysis": sub, "p_holm": p, "F_condition_met": P.contrast_ok({**q, "p_holm": p}, margin), "recall_condition_met": q["d_Recall@10_lo"] > -A.RECALL_MARGIN,
                      "display_change_below_10pct": bool(q["display_change"] < R.WEAK_DISPLAY_CHANGE)})
            rows.append(q)
        for b in A.BACKBONES:
            for c in D.KINDS.values():
                n, v = (next(q for q in F if (q["backbone"], q["controller"], q["comparison"]) == (b, c, w)) for w in ("KG - NoKG", "KG - value-matched placebo"))
                reads.append({"analysis": sub, "backbone": b, "controller": c, "reading": P.reading(n, v, margin), "recall_condition_met_in_both": n["recall_condition_met"] and v["recall_condition_met"]})
    q = pd.DataFrame(rows).merge(before(), on=["backbone", "turns", "controller", "comparison"], how="left", validate="many_to_one")
    front = ["analysis", "backbone", "controller", "comparison", "F_condition_met", "recall_condition_met", "F_x_n5", "F_y_n5", "d_F_n5", "d_F_n5_lo", "d_F_n5_hi", "p_holm", "before_d_F_n5", "before_d_F_n5_lo", "before_d_F_n5_hi", "display_change"]
    return q[front + [c for c in q.columns if c not in front]], pd.DataFrame(reads)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    t0, info, L = time.time(), P.amendment_info(), M.load_labels("new")
    cfg, man = M.config("new", a.smoke), json.loads((E13.OUT / "experiment_manifest.json").read_text(encoding="utf-8"))
    if man["smoke"] or man["label_file_sha256"] != L.sha256 or tuple(man["config"]["lams"]) != M.LAMS or tuple(man["config"]["omegas"]) != A.OMEGAS:
        raise ValueError("the 23.13 run used another configuration")
    if a.check_only:
        for b in A.BACKBONES:
            c = Check(b, L, cfg, man, False, a.workers)
            c.check_saved(); c.placebo_lists()
        return
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    if a.smoke and a.out == OUT:
        raise ValueError("--smoke needs its own --out")
    a.out.mkdir(parents=True)
    sys.stdout = tee = E10.Tee(a.out / "console_output.log")
    print("amendment", info, "\nEXPLORATORY validity check, designed after seeing 23.20; margin:", L.margin)
    parts, passes = {k: [] for k in ("counts", "desc", "C", "tab", "fold", "runs", "left", "sel", "settings")}, {}
    for b in A.BACKBONES:
        c = Check(b, L, cfg, man, a.smoke, a.workers)
        c.check_saved()
        parts["counts"] += c.counts()
        parts["desc"] += c.describe(c.placebo_lists())
        c.rerun()
        t1 = time.time()
        C, tab, fold, runs, left = c.analyse()
        parts["C"] += C
        for k, v in zip(("tab", "fold", "runs", "left"), (tab, fold, runs, left)):
            parts[k].append(v)
        parts["sel"] += c.new.selected
        _, s = c.new.settings()
        for (sub, k, seed), (V, _) in c.res.items():
            g, v0 = np.array(M.grid(M.RSKG, cfg)), c.new.V["main", sub, M.BB, 0].sum(axis=1)
            m, m0 = A.summarize(V.sum(axis=1), L.S, L.S3), A.summarize(v0, L.S, L.S3)
            s = pd.concat([s, pd.DataFrame({"backbone": b, "analysis": "main", "turns": sub, "system": P.PLACEBO[k], "seed": seed, "omega": g[:, 0], "strength": g[:, 1], **m, **{f"{u}_retention": m[u] / m0[u][0] for u in M.UT},
                                            "coverage_ok": m["covered_n5"] >= m0["covered_n5"][0]})], ignore_index=True)
        parts["settings"].append(s)
        passes[b] = c.passes
        print(f"{b}: analysis {time.time() - t1:.0f} s", flush=True)
    Q, reads = readings(pd.DataFrame(parts["C"]), L.margin)
    sel = pd.DataFrame(parts["sel"])
    params = sel.groupby(["backbone", "turns", "system"], sort=False).agg(folds_and_seeds=("fold", "size"), fallback=("fallback_backbone", "mean"), lambda_median=("strength", "median"), lambda_min=("strength", "min"), lambda_max=("strength", "max"),
                                                                          omega_mean=("omega", "mean"), at_edge=("strength_at_edge", "mean")).reset_index()
    files = {"readings": reads, "contrasts": Q, "description_before_removal": pd.DataFrame(parts["desc"]), "removal_counts": pd.DataFrame(parts["counts"]), "main_table": pd.concat(parts["tab"]), "main_table_by_fold": pd.concat(parts["fold"]),
             "placebo_by_seed": pd.concat(parts["runs"]), "selected_parameters": params, "selected_settings": sel, "possible_untagged_mentions": pd.concat(parts["left"]), "all_settings": pd.concat(parts["settings"])}
    for k, v in files.items():
        v.to_csv(a.out / f"{k}.csv", index=False)
    (a.out / "tables.tex").write_text(E10.tex(Q[Q.analysis == ALL], {"backbone": "Backbone", "controller": "Controller", "comparison": "Comparison", "F_x_n5": "$F$ KG", "F_y_n5": "$F$ other", "d_F_n5": r"$\Delta F$", "d_F_n5_lo": "low", "d_F_n5_hi": "high",
                                      "p_holm": "$p$ Holm", "d_Recall@10": r"$\Delta$R@10", "d_Recall@10_lo": "low", "d_Recall@10_hi": "high"},
                                      "After removing movies already mentioned in the dialogue, $r=.97$ (exploratory, post hoc, development data).", "tab:2323"), encoding="utf-8")
    if a.smoke:
        print("smoke run finished, rows:", {k: len(v) for k, v in files.items()})
    else:
        pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 200, "display.float_format", "{:.4f}".format)
        cols = {"contrasts": ["analysis", "backbone", "controller", "comparison", "F_condition_met", "F_x_n5", "F_y_n5", "d_F_n5", "d_F_n5_lo", "d_F_n5_hi", "p_holm", "before_d_F_n5", "display_change", "d_Recall@10", "d_Recall@10_lo", "d_Recall@10_hi", "recall_condition_met"],
                "main_table": ["backbone", "turns", "system", "runs", "F_n5", "covered_n5", *M.UT, "Recall@10_retention", "NDCG@10_retention", "fallback_folds"]}
        for k in ("readings", "contrasts", "description_before_removal", "removal_counts", "main_table", "selected_parameters", "possible_untagged_mentions"):
            v = files[k][cols[k]] if k in cols else files[k]
            print(f"\n{k.upper()}\n", (v.T if k == "removal_counts" else v).to_string(index=k == "removal_counts"))
    X.write_manifest(a.out, "23.23_repeated_movies", Path(__file__), {
        "amendment": info, "exploratory": True, "designed_after_seeing": ["23.13", "23.14", "23.17", "23.18", "23.20"], "validity_check_not_a_new_placebo": True, "smoke": a.smoke, "labels": "new", "label_file_sha256": L.sha256,
        "split_scored": "validation warm + tune only", "heldout_used": False, "test_loaded": False, "config": {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()}, "retention": r97, "folds": A.N_FOLDS, "fold_seed": A.FOLD_SEED,
        "bootstrap_seed": E13.SEED_BOOT, "placebo_seed_resampling_seed": E13.SEED_RESAMPLE, "F_margin": L.margin, "recall_margin": A.RECALL_MARGIN, "mention_rule": "tags, entity links to catalogue movies and second ids, in earlier turns only",
        "manifest_23_13_sha256": X.sha256(E13.OUT / "experiment_manifest.json"), "manifest_23_20_sha256": X.sha256(E20.OUT / "experiment_manifest.json"), "lists_from_23_13": man["local_lists_sha256"],
        "full_scores_sha256": {b: X.sha256(v[0]) for b, v in P.SCORES.items()}, "kbrd_inputs_sha256": {k: X.sha256(v) for k, v in KB.KBRD_PATHS.items()},
        "dialogue_inputs_sha256": {f: X.sha256(ROOT / "data/dataset/redial/nltk" / f) for f in ("valid_data.json", "entity2id.json")}, "module_sha256": X.sha256(ROOT / "revised_faircrs/repeated_2323.py"),
        "workers": a.workers, "passes": passes, "deviations": [], "runtime_s": round(time.time() - t0, 1)})
    print(f"runtime {time.time() - t0:.0f} s, output {a.out}")
    tee.flush()


if __name__ == "__main__":
    main()
