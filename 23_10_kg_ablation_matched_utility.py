#!/usr/bin/env python
"""Experiment 23.10: does KG evidence help at matched utility? (RQ1)

Follows docs/PROTOCOL_23_10_to_23_12.md (Sections 3-12, 14). Warm + tune validation only, five
cross-fitting folds by conversation, one zero ledger per fold. No held-out or test data are loaded.

Run:   .venv/Scripts/python.exe 23_10_kg_ablation_matched_utility.py
Smoke: add --smoke --out <scratch folder>  (few conversations; prints checks and timing, no effects)
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from revised_faircrs import ablation_2310 as A
from revised_faircrs import experiment as X
from revised_faircrs import heldout_2308 as H
from revised_faircrs import kbrd_2309 as KB
from revised_faircrs.targets_2310 import dedupe_targets, target_counts

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_10_kg_ablation"
PROTOCOL = "docs/PROTOCOL_23_10_to_23_12.md"
R_PRIMARY, R_ALL = 0.97, (0.97, 0.99, 0.98, 0.95)
SHARES = (0.25, 0.15, 0.10)
CURVE_GRID = np.round(np.arange(0.95, 1.0001, 0.01), 2)
SEED_BOOT, SEED_RESAMPLE = 23100, 23101
UT = ("Recall@10", "NDCG@10", "MRR@10")


def config(smoke):
    if smoke:
        return {"lams": (1.0, 4.0, 16.0), "dense": (0.5, 2.0, 8.0, 32.0), "omegas": (0.0, 0.5, 0.75), "seeds": (1, 2), "reps": 100}
    return {"lams": A.LAMS, "dense": A.LAMS_DENSE, "omegas": A.OMEGAS, "seeds": tuple(range(1, 21)), "reps": 2000}


def grid(arm, cfg):
    """(kind, [(omega, lambda), ...]) of one arm (Sections 5, 6)."""
    kind = "fairco" if arm.startswith("Cat") else "ratio"
    if arm == "Backbone":
        return kind, [(1.0, 0.0)]
    lams = cfg["dense"] if arm == "NoKG-dense" else cfg["lams"]
    oms = (1.0,) if arm in ("NoKG", "NoKG-dense", "Cat-FairCo") else cfg["omegas"]
    return kind, [(o, l) for o in oms for l in lams]


# ----------------------------------------------------------------------------- workers
_G = {}


def _init(backbone, S, S3, sets, cfg):
    _G.update(b=backbone, S=S, S3=S3, sets=sets, cfg=cfg)


def _run(task):
    """All settings of one arm on every fold: metric vectors and displayed catalog rows."""
    subset, arm, seed = task
    S, S3, folds = _G["S"], _G["S3"], _G["sets"][subset]
    if seed:
        folds = [A.with_kappa(f, seed, _G["b"], arm == "KG-shuffled-all") for f in folds]
    kind, gr = grid(arm, _G["cfg"])
    V = np.zeros((len(gr), len(folds), S.n_cells + S3.n_cells + 4))
    L = [np.zeros((len(gr), len(f), A.K), dtype=np.int16) for f in folds]
    for i, (o, l) in enumerate(gr):
        for j, f in enumerate(folds):
            res = A.run_lists(f, S, kind, o, l)
            V[i, j] = A.fold_vector(f, res, S, S3)
            L[j][i] = np.stack(res.rows)
    return task, V, L


# ----------------------------------------------------------------------------- one backbone
class Study:
    def __init__(self, backbone, S, S3, cfg, workers, smoke):
        self.b, self.S, self.S3, self.cfg = backbone, S, S3, cfg
        self.cat = np.asarray(S.catalog)
        full = A.load_turns(backbone, S)
        self.full_count = (len(full), len({t.conv for t in full}))
        if not smoke and self.full_count != (1794, 707):
            raise ValueError(f"unexpected turn/conversation counts {self.full_count}")
        self.fold_of = A.assign_folds(t.conv for t in full)
        if smoke:
            keep = {c for j in range(A.N_FOLDS) for c in sorted(c for c, f in self.fold_of.items() if f == j)[:15]}
            full = [t for t in full if t.conv in keep]
        self.full = full
        self.counts = target_counts(full)
        listed = {t.sid: list(t.targets) for t in full}
        red = [A.reduce_pool(t, S) for t in dedupe_targets(full)]
        for t in red:
            t.listed = listed[t.sid]
        rules = {"all": lambda t: True, "no_kg_turns_removed": lambda t: not t.no_kg}
        if any(t.flat for t in red):
            rules["near_flat_removed"] = lambda t: not t.flat
        self.sets = {k: [[t for t in red if self.fold_of[t.conv] == j and f(t)] for j in range(A.N_FOLDS)]
                     for k, f in rules.items()}
        tasks = []
        for sub in self.sets:
            tasks += [(sub, "KG-shuffled", s) for s in cfg["seeds"]]
            tasks += [(sub, a, 0) for a in ("KG", "NoKG", "Backbone")]
        tasks += [("all", "KG-shuffled-all", s) for s in cfg["seeds"]]
        tasks += [("all", a, 0) for a in ("Cat-FairCo+KG", "Cat-FairCo", "NoKG-dense")]
        self.V, self.L = {}, {}
        t0 = time.time()
        with Pool(workers, _init, (backbone, S, S3, self.sets, cfg)) as pool:
            for task, V, L in pool.imap_unordered(_run, tasks):
                self.V[task], self.L[task] = V, L
        self.passes = sum(len(grid(a, cfg)[1]) for _, a, _ in tasks)
        self.t_run = time.time() - t0
        self.selected, self.tables, self.folds_tab, self.contr, self.seed_rows = [], [], [], [], []

    def turns(self, sub):
        return [t for f in self.sets[sub] for t in f]

    # ---- selection on four folds, evaluation on the fifth
    def pick(self, sub, arm, seed, rule, value, only_omega=None):
        base = arm.replace("-w.5", "")
        V, V0 = self.V[sub, base, seed], self.V[sub, "Backbone", 0]
        gr = grid(base, self.cfg)[1]
        idx = [i for i, (o, _) in enumerate(gr) if only_omega is None or o == only_omega]
        om, la = [gr[i][0] for i in idx], [gr[i][1] for i in idx]
        fn = {"primary": A.select, "neighbourhood": A.select_neighbourhood, "reverse": A.select_reverse}[rule]
        out = []
        for j in range(A.N_FOLDS):
            rest = [k for k in range(A.N_FOLDS) if k != j]
            i = fn(V[idx][:, rest].sum(axis=1), V0[:, rest].sum(axis=1), om, la, self.S, self.S3, value)
            out.append(None if i is None else idx[i])
            o, l = (np.nan, 0.0) if i is None else gr[idx[i]]
            self.selected.append({"backbone": self.b, "turns": sub, "rule": rule, "value": value, "arm": arm, "seed": seed,
                                  "fold": j, "omega": o, "lambda": l, "fallback_backbone": i is None,
                                  "lambda_at_edge": i is not None and l in (min(la), max(la)),
                                  "omega_at_edge": i is not None and len(set(om)) > 1 and o in (min(om), max(om))})
        return out

    def lists(self, sub, arm, seed, picks):
        """Displayed movie ids over the five evaluation folds, in the order of self.turns(sub)."""
        base = arm.replace("-w.5", "")
        rows = [self.L[sub, "Backbone", 0][j][0] if i is None else self.L[sub, base, seed][j][i] for j, i in enumerate(picks)]
        return list(self.cat[np.concatenate(rows)])

    def analyse(self, sub, rule, value, arms, seed_arms, contrasts, label):
        """Select, build pooled lists, bootstrap, and store tables and contrasts."""
        T = self.turns(sub)
        systems = {"Backbone": self.lists(sub, "Backbone", 0, [0] * A.N_FOLDS)}
        for a in arms:
            systems[a] = self.lists(sub, a, 0, self.pick(sub, a, 0, rule, value, 0.5 if a.endswith("-w.5") else None))
        for a in seed_arms:
            for s in self.cfg["seeds"]:
                systems[f"{a}#{s}"] = self.lists(sub, a, s, self.pick(sub, a, s, rule, value))
        gb = A.GroupBootstrap(T, systems, [self.S, self.S3], self.cfg["reps"], SEED_BOOT)
        self._table(label, T, systems, gb)
        rows = {}
        for x, y in contrasts:
            ys = [k for k in systems if k.split("#")[0] == y]
            r = {"backbone": self.b, "analysis": label, "contrast": f"{x} - {y}",
                 **gb.group_contrast(x, ys, SEED_RESAMPLE if len(ys) > 1 else None)}
            rows[f"{x} - {y}"] = r
            self.contr.append(r)
        return systems, rows

    def _table(self, label, T, systems, gb):
        fold = np.array([self.fold_of[t.conv] for t in T])
        convf = np.array([self.fold_of[c] for c in sorted({t.conv for t in T})])
        lev = lambda m: self.S.level[self.S.row_of[int(m)]]
        for scope in ["pooled", *range(A.N_FOLDS)]:
            cm = np.ones(len(convf), bool) if scope == "pooled" else convf == scope
            tm = np.ones(len(T), bool) if scope == "pooled" else fold == scope
            vec = {k: np.concatenate([E[0][cm].sum(0), E[1][cm].sum(0), U[cm].sum(0)]) for k, (E, U) in gb.aggs.items()}
            M = A.summarize(np.stack(list(vec.values())), self.S, self.S3)
            D, _, inC = H._cat_terms(np.stack([v[:self.S.n_cells] for v in vec.values()]), self.S)
            sh = inC.all(axis=0)
            out = []
            for i, (k, lists) in enumerate(systems.items()):
                r = {"backbone": self.b, "analysis": label, "scope": scope, "system": k, "F_shared": D[i, sh].mean() if sh.any() else np.nan,
                     "shared_categories": int(sh.sum()), **{m: v[i] for m, v in M.items()}, "coverage": M["covered_n5"][i] / len(self.S.categories)}
                r.update({f"{m}_retention": M[m][i] / M[m][0] for m in UT})
                if scope == "pooled":
                    hits = [(m in set(map(int, l)), lev(m)) for t, l in zip(T, lists) for m in t.targets]
                    for p in (0, 1, 2):
                        r[f"targets_L{p + 1}"], r[f"hits_L{p + 1}"] = sum(v == p for _, v in hits), sum(h for h, v in hits if v == p)
                    old = [m in set(map(int, l)) for t, l in zip(T, lists) for m in t.listed]
                    r["Recall@10_old_count"] = float(np.mean(old))
                    r["labelled_exposure_share"] = self._labelled(lists)
                out.append(r)
            df = pd.DataFrame(out)
            df["arm"] = df.system.str.split("#").str[0]
            num = [c for c in df.columns if c not in ("backbone", "analysis", "scope", "system", "arm")]
            g = df.groupby("arm", sort=False)[num]
            t = g.mean().reset_index().merge(g.size().rename("runs").reset_index(), on="arm")
            t["F_n5_sd_over_seeds"] = df.groupby("arm", sort=False).F_n5.std().values
            t.insert(0, "scope", scope); t.insert(0, "analysis", label); t.insert(0, "backbone", self.b)
            (self.tables if scope == "pooled" else self.folds_tab).append(t)
            if scope == "pooled" and label == "primary":
                self.seed_rows += [r for r in out if "#" in r["system"]]

    def _labelled(self, lists):
        w = A.W
        c = A.comparable(self.S, np.arange(len(self.cat)))
        return float(np.mean([w @ c[[self.S.row_of[int(m)] for m in l]] for l in lists]) / w.sum())

    # ---- protocol analyses
    def run(self):
        sa, all_arms = ["KG-shuffled", "KG-shuffled-all"], ["NoKG", "KG", "KG-w.5", "Cat-FairCo", "Cat-FairCo+KG"]
        con = [("KG", "NoKG"), ("KG", "KG-shuffled"), ("KG", "KG-shuffled-all"), ("KG-w.5", "NoKG"), ("Cat-FairCo+KG", "Cat-FairCo"),
               ("KG", "Backbone"), ("NoKG", "Backbone"), ("Cat-FairCo", "Backbone"), ("Cat-FairCo+KG", "Backbone")]
        self.prim = {}
        for r in R_ALL:
            lab = "primary" if r == R_PRIMARY else f"r={r}"
            arms = all_arms + (["NoKG-dense"] if r == R_PRIMARY else [])
            sysm, rows = self.analyse("all", "primary", r, arms, sa, con + ([("KG", "NoKG-dense")] if r == R_PRIMARY else []), lab)
            if r == R_PRIMARY:
                self.systems, self.prim["primary"] = sysm, rows
        core, cc = ["NoKG", "KG"], [("KG", "NoKG"), ("KG", "KG-shuffled")]
        nb = ["NoKG", "KG", "Cat-FairCo", "Cat-FairCo+KG"]
        self.prim["neighbourhood"] = self.analyse("all", "neighbourhood", R_PRIMARY, nb, sa[:1], cc + [("Cat-FairCo+KG", "Cat-FairCo")], "neighbourhood")[1]
        for q in SHARES:
            self.analyse("all", "reverse", q, nb, sa[:1], cc + [("Cat-FairCo+KG", "Cat-FairCo")], f"reverse_F<={q}")
        for sub in self.sets:
            if sub != "all":
                self.prim[sub] = self.analyse(sub, "primary", R_PRIMARY, core, sa[:1], cc, sub)[1]
        self.describe()

    def describe(self):
        S, T, sel = self.S, self.turns("all"), pd.DataFrame(self.selected)
        P = sel[(sel.turns == "all") & (sel.rule == "primary") & (sel.value == R_PRIMARY)]
        # how much each placebo changes, on inputs and on displayed lists at KG's own settings
        self.change, kg = [], P[P.arm == "KG"].sort_values("fold")
        gr = grid("KG", self.cfg)[1]
        kgp = [None if f else gr.index((o, l)) for f, o, l in zip(kg.fallback_backbone, kg.omega, kg["lambda"])]
        LK = self.lists("all", "KG", 0, kgp)
        for a in ("KG-shuffled", "KG-shuffled-all"):
            acc, dc = {p: [] for p in (0, 1, 2, "all")}, []
            for s in self.cfg["seeds"]:
                ch = [(t.lev[t.comp], (A.shuffled_kappa(t, s, self.b, a.endswith("-all")) != t.kappa)[t.comp]) for t in T]
                lv, cg = np.concatenate([c[0] for c in ch]), np.concatenate([c[1] for c in ch])
                for p in (0, 1, 2):
                    acc[p].append((cg[lv == p].mean(), cg[lv == p].sum(), (lv == p).sum()))
                acc["all"].append((cg.mean(), cg.sum(), len(cg)))
                turn_ch = np.mean([c[1].any() for c in ch])
                dc.append((A.display_change(T, LK, self.lists("all", a, s, kgp), S), turn_ch))
            for p, v in acc.items():
                m = np.mean(v, axis=0)
                self.change.append({"backbone": self.b, "placebo": a, "level": p if p == "all" else p + 1, "share_changed": m[0], "mean_values_changed": m[1],
                                    "candidates": int(m[2]), "turns_changed": np.mean([d[1] for d in dc]), "display_change_at_KG_settings": np.mean([d[0] for d in dc])})
        # first exposure per category and fold
        self.first = []
        for k in ("Backbone", "NoKG", "KG", "Cat-FairCo"):
            pos = 0
            for j, f in enumerate(self.sets["all"]):
                first = {}
                for n, l in enumerate(self.systems[k][pos:pos + len(f)]):
                    e = S.B[[S.row_of[int(m)] for m in l]].sum(axis=0)
                    for c in np.unique(S.cell_cat[e > 0]):
                        first.setdefault(int(c), n)
                pos += len(f)
                self.first += [{"backbone": self.b, "system": k, "fold": j, "category": c, "first_turn_index": first.get(i, np.nan),
                                "fold_turns": len(f)} for i, c in enumerate(S.categories)]
        # single run over all turns with the most frequently selected setting
        self.single, seq = [], sorted(T, key=lambda t: t.sid)
        v0 = None
        for k in ("Backbone", "NoKG", "KG", "Cat-FairCo", "Cat-FairCo+KG"):
            c = Counter((float(l), -float(o)) for l, o, f in zip(P[P.arm == k]["lambda"], P[P.arm == k].omega, P[P.arm == k].fallback_backbone) if not f)
            l, o = (0.0, -1.0) if not c else min(c, key=lambda z: (-c[z], z))
            m = A.summarize(A.fold_vector(seq, A.run_lists(seq, S, grid(k, self.cfg)[0], -o, l), S, self.S3), S, self.S3)
            v0 = v0 or m
            self.single.append({"backbone": self.b, "system": k, "omega": -o, "lambda": l, "folds_selecting_it": c.get((l, o), 0), "F_n5": m["F_n5"][0],
                                "covered_n5": m["covered_n5"][0], **{u: m[u][0] for u in UT}, **{f"{u}_retention": m[u][0] / v0[u][0] for u in UT}})
        # curves over all settings, pooled over folds (no cross-fitting: descriptive)
        self.curve, self.settings = [], []
        b0 = A.summarize(self.V["all", "Backbone", 0].sum(axis=1), S, self.S3)
        acc = {}
        for (sub, a, s), V in self.V.items():
            gr = grid(a, self.cfg)[1]
            for j in range(A.N_FOLDS):
                m = A.summarize(V[:, j], S, self.S3)
                self.settings.append(pd.DataFrame({"backbone": self.b, "turns": sub, "arm": a, "seed": s, "fold": j, "omega": [g[0] for g in gr],
                                                   "lambda": [g[1] for g in gr], **m, "pairs": V[:, j, -1]}))
            if sub == "all" and a != "Backbone":
                m = A.summarize(V.sum(axis=1), S, self.S3)
                acc.setdefault(a, []).append(A.interpolate_curve(m["Recall@10"] / b0["Recall@10"], m["F_n5"], m["covered_n5"] >= b0["covered_n5"], CURVE_GRID))
        for a, v in acc.items():
            v = np.array(v)
            self.curve += [{"backbone": self.b, "arm": a, "recall_retention": x, "F_n5": v[:, i].mean() if np.isfinite(v[:, i]).all() else np.nan,
                            "runs_with_value": int(np.isfinite(v[:, i]).sum())} for i, x in enumerate(CURVE_GRID)]


# ----------------------------------------------------------------------------- decisions, output
def decide_all(studies, analysis, nokg="NoKG"):
    """Holm over the four contrasts of one analysis, then the ordered rule per backbone."""
    keys = [f"KG - {nokg}", "KG - KG-shuffled"]
    rows = [{**(st.prim[analysis] if analysis in st.prim else st.prim["primary"])[k]} for st in studies for k in keys]
    for r, p in zip(rows, A.holm([r["p_raw"] for r in rows])):
        r["p_holm"] = p
    dec = []
    for i, st in enumerate(studies):
        lab, chk = A.decide(rows[2 * i], rows[2 * i + 1])
        dec.append({"backbone": st.b, "analysis": analysis if nokg == "NoKG" else f"{analysis} with {nokg}", **chk, "outcome": lab})
    return rows, dec


def tex(df, cols, caption, label):
    f = lambda v: f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v).replace("_", r"\_").replace("%", r"\%")
    body = "\n".join(" & ".join(f(v) for v in r) + r" \\" for r in df[list(cols)].itertuples(index=False))
    return "\n".join([r"\begin{table}[t]\centering", rf"\caption{{{caption}}}\label{{{label}}}", rf"\begin{{tabular}}{{{'l' * 2 + 'r' * (len(cols) - 2)}}}",
                      r"\toprule", " & ".join(cols.values()) + r" \\", r"\midrule", body, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def protocol_info():
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if run("status", "--porcelain", "--", PROTOCOL):
        raise RuntimeError("the protocol differs from its committed version")
    return {"path": PROTOCOL, "commit": run("log", "-1", "--format=%H", "--", PROTOCOL), "sha256": X.sha256(ROOT / PROTOCOL)}


class Tee:
    def __init__(self, path):
        self.f, self.o = open(path, "w", encoding="utf-8"), sys.stdout

    def write(self, s):
        self.f.write(s); self.o.write(s)

    def flush(self):
        self.f.flush(); self.o.flush()


def smoke_checks(st):
    """Real-data checks against full pools and against saved 23.07 / 23.09 tune results."""
    S, k = st.S, 0
    for kind, o, l in (("ratio", 0.0, 16.0), ("ratio", 1.0, 4.0), ("fairco", 0.5, 16.0)):
        full = A.run_lists(st.full, S, kind, o, l).lists
        red = A.run_lists([A.reduce_pool(t, S) for t in st.full], S, kind, o, l).lists
        assert all(np.array_equal(a, b) for a, b in zip(full, red)); k += 1
    tune = [A.reduce_pool(t, S) for t in A.load_turns(st.b, S) if t.split == "tune"]
    f = {"KGSF": "experiment_23_07_tune_final/points.csv", "KBRD": "experiment_23_09_kbrd_val/step2b_tune_points.csv"}[st.b]
    P = pd.read_csv(ROOT / "results_revised_23" / f)
    for o, l in ((1.0, 4.0), (0.5, 12.0)):
        m = A.summarize(A.fold_vector(tune, A.run_lists(tune, S, "ratio", o, l), S, st.S3), S, st.S3)
        ref = P[P.method.str.startswith("Form1") & (P.w0 == o) & (P.lam == l)].iloc[0]
        for a, c in (("F_n5", "F_n5"), ("F_n3", "F_n3"), ("Recall@10", "Recall@10"), ("NDCG@10", "NDCG@10")):
            assert abs(m[a][0] - ref[c]) < 1e-9, (st.b, o, l, a)
        k += 1
    print(f"{st.b}: {k} correctness checks passed")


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
    t0, cfg, prot = time.time(), config(a.smoke), protocol_info()
    S, S3 = A.load_structures()
    a.out.mkdir(parents=True)
    sys.stdout = tee = Tee(a.out / "console_output.log")
    print("protocol", prot)
    studies = []
    for b in A.BACKBONES:
        st = Study(b, S, S3, cfg, a.workers, a.smoke)
        t1 = time.time()
        st.run()
        print(f"{b}: turns {len(st.full)}, targets {st.counts}, passes {st.passes}, grid {st.t_run:.0f} s, analysis {time.time() - t1:.0f} s", flush=True)
        if a.smoke:
            smoke_checks(st)
        studies.append(st)

    prim, dec = decide_all(studies, "primary")
    for nm, nk in (("primary", "NoKG-dense"), ("neighbourhood", "NoKG"), ("no_kg_turns_removed", "NoKG"), ("near_flat_removed", "NoKG")):
        dec += decide_all(studies, nm, nk)[1]
    cat = lambda attr: pd.concat([x if isinstance(x, pd.DataFrame) else pd.DataFrame([x]) for st in studies for x in getattr(st, attr)], ignore_index=True)
    flat = lambda attr: pd.DataFrame([r for st in studies for r in getattr(st, attr)])
    T, C = cat("tables"), flat("contr")
    is_sens = C.analysis.isin(["neighbourhood", "no_kg_turns_removed", "near_flat_removed"]) | C.contrast.str.contains("dense")
    files = {
        "folds": pd.DataFrame([{"conv_id": c, "fold": f} for c, f in sorted(studies[0].fold_of.items())]),
        "all_settings_by_fold": cat("settings"), "selected_settings": flat("selected"), "main_table": T, "main_table_by_fold": cat("folds_tab"),
        "primary_contrasts": pd.DataFrame(prim), "secondary_contrasts": C[~is_sens & ~C.analysis.str.startswith("reverse")], "sensitivity": C[is_sens],
        "reverse_direction": C[C.analysis.str.startswith("reverse")], "decision": pd.DataFrame(dec), "placebo_by_seed": flat("seed_rows"),
        "placebo_change_rates": flat("change"), "interpolated_curves": flat("curve"), "first_exposure": flat("first"), "single_run_check": flat("single"),
        "longtail_recall": T[["backbone", "analysis", "arm", "runs", *[f"{q}_L{p}" for p in (1, 2, 3) for q in ("targets", "hits")]]],
        "displayed_lists_selected": pd.DataFrame([{"backbone": st.b, "system": k, "source_record_index": t.sid, "conv_id": t.conv, "fold": st.fold_of[t.conv],
                                                   "top10_movie_ids": json.dumps([int(m) for m in l])}
                                                  for st in studies for k, ls in st.systems.items() for t, l in zip(st.turns("all"), ls)]),
    }
    for k, v in files.items():
        v.to_csv(a.out / f"{k}.csv", index=False)
    mt, pc = T[T.analysis == "primary"], files["primary_contrasts"]
    (a.out / "tables.tex").write_text(
        tex(mt, {"backbone": "Backbone", "arm": "System", "F_shared": "$F$ shared", "F_n5": "$F$ own", "coverage": "Cov.", "Recall@10": "R@10", "NDCG@10": "N@10",
                 "MRR@10": "MRR@10", "Recall@10_retention": "R ret.", "NDCG@10_retention": "N ret."},
            "Cross-fitted results at $r=.97$ on warm and tune validation (development evidence).", "tab:2310main") +
        tex(pc, {"backbone": "Backbone", "contrast": "Contrast", "d_F_n5": r"$\Delta F$", "d_F_n5_lo": "low", "d_F_n5_hi": "high", "p_raw": "$p$", "p_holm": "$p$ Holm",
                 "d_Recall@10": r"$\Delta$R@10", "d_Recall@10_lo": "low", "d_Recall@10_hi": "high"},
            "Primary contrasts; negative $\\Delta F$ favours the graph.", "tab:2310prim"), encoding="utf-8")
    if a.smoke:
        print(f"smoke finished: {len(files)} tables, rows {({k: len(v) for k, v in files.items()})}")
    else:
        pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400, "display.float_format", "{:.4f}".format)
        print("\nDECISION\n", files["decision"].to_string(index=False))
        keep = ["backbone", "contrast", "F_x_n5", "F_y_n5", "shared_n5", "d_F_n5", "d_F_n5_lo", "d_F_n5_hi", "p_raw", "p_holm", "d_Recall@10", "d_Recall@10_lo", "d_Recall@10_hi"]
        print("\nPRIMARY\n", pc[keep].to_string(index=False))
    X.write_manifest(a.out, "23.10_kg_ablation_matched_utility", Path(__file__), {
        "protocol": prot, "smoke": a.smoke, "split_scored": "validation warm + tune only", "heldout_loaded": False, "test_loaded": False,
        "config": {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()}, "folds": A.N_FOLDS, "fold_seed": A.FOLD_SEED,
        "bootstrap_seed": SEED_BOOT, "placebo_seed_resampling_seed": SEED_RESAMPLE, "retention": list(R_ALL), "reverse_shares": list(SHARES),
        "F_margin": A.F_MARGIN, "recall_margin": A.RECALL_MARGIN, "near_flat_std": A.FLAT_STD, "targets": {st.b: st.counts for st in studies},
        "kbrd_inputs_sha256": {k: X.sha256(v) for k, v in KB.KBRD_PATHS.items()}, "workers": a.workers, "passes": {st.b: st.passes for st in studies},
        "deviations": [], "runtime_s": round(time.time() - t0, 1)})
    print(f"runtime {time.time() - t0:.0f} s, output {a.out}")
    tee.flush()


if __name__ == "__main__":
    main()
