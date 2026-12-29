#!/usr/bin/env python
"""Experiment 23.13: the graph ablation of 23.10 with MovieLens genre labels (development run).

This is NOT the final-test script to which the original brief gave this number (now 23_15_F5_kgsf_test.py).
Follows docs/AMENDMENT_2_NEW_LABELS.md (Section 16), comparisons 1-5 and 11. Warm + tune validation only,
the five folds of 23.10. No held-out or test data are loaded.

Run:       .venv/Scripts/python.exe 23_13_kg_ablation_movielens.py
Smoke:     add --smoke --out <scratch> --lists <scratch>          (prints checks and timing, no effects)
Reproduce: add --reproduce-old --out <scratch> --lists <scratch>  (old labels, grid and margin; must equal 23.10)
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import importlib
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from revised_faircrs import ablation_2310 as A
from revised_faircrs import experiment as X
from revised_faircrs import kbrd_2309 as KB
from revised_faircrs import movielens_2313 as M

E10 = importlib.import_module("23_10_kg_ablation_matched_utility")   # Tee, tex (unchanged)
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_13_kg_ablation_ml"
LISTS = ROOT / "results_revised_23" / "phase_3B_local" / "experiment_23_13_lists"
SAVED = ROOT / "results_revised_23" / "experiment_23_10_kg_ablation"
AMENDMENT = "docs/AMENDMENT_2_NEW_LABELS.md"
SEED_BOOT, SEED_RESAMPLE = 23100, 23101
ALL = "all"
FAMILY = {M.RS: (M.RSKG, M.RSSH, M.RSD), M.CF: (M.CFKG, M.CFSH, M.CFD)}      # controller: (KG, placebo, dense no-KG)
NAME_2310 = {M.BB: "Backbone", M.RS: "NoKG", M.RSKG: "KG", M.RSSH: "KG-shuffled", M.RSSA: "KG-shuffled-all", M.CF: "Cat-FairCo", M.CFKG: "Cat-FairCo+KG", M.RSD: "NoKG-dense"}


def amendment_info():
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if run("status", "--porcelain", "--", AMENDMENT):
        raise RuntimeError("the amendment differs from its committed version")
    return {"path": AMENDMENT, "commit": run("log", "-1", "--format=%H", "--", AMENDMENT), "sha256": X.sha256(ROOT / AMENDMENT)}


def task_list(st):
    """Comparisons 1-5: 26,681 passes over both backbones with the full configuration."""
    seeds, out = st.cfg["seeds"], []
    for sub in st.sets:
        out += [("main", sub, s, k) for s in (M.RSSH, M.CFSH) for k in seeds] + [("main", sub, s, 0) for s in (*M.ARMS, M.BB)]
    return out + [("main", ALL, M.RSSA, k) for k in seeds] + [("main", ALL, s, 0) for s in (M.RSD, M.CFD)]


class Ablation(M.Study):
    def run(self):
        self.out = {k: [] for k in ("tables", "by_fold", "contrasts", "rescored", "seeds", "change")}
        genres = [f"without {g}" for g in self.S.categories] + ["without set A", "without set B"]
        for sub in self.sets:
            for r in M.R_ALL if sub != M.NOKG_TURNS else (M.R_PRIMARY,):
                dense = sub == ALL and r == M.R_PRIMARY
                systems = [*M.ARMS, M.RSSH, M.CFSH] + ([M.RSSA] if sub == ALL else []) + ([M.RSD, M.CFD] if dense else [])
                rows, fb = self.select_all("main", sub, r, systems)
                turns, head = self.turns(sub), {"backbone": self.b, "turns": sub, "r": r}
                gb = M.Boot(turns, self.as_lists(rows), [self.S, self.S3], self.cfg["reps"], SEED_BOOT)
                pooled, folds, runs = self.tables(head, turns, rows, fb, gb)
                self.out["tables"].append(pooled); self.out["by_fold"].append(folds)
                self.out["seeds"].append(runs[runs.name.str.contains("#")])
                pairs = []
                for c, (kg, sh, ds) in FAMILY.items():
                    pairs += [(c, kg, c), (c, kg, sh)] + ([(c, kg, M.RSSA)] if c == M.RS and sub == ALL else []) + ([(c, kg, ds)] if dense else [])
                for c, x, y in pairs:
                    ys = [k for k in rows if k.split("#")[0] == y]
                    hd = {**head, "controller": c, "contrast": f"{x} - {y}", "x": x, "y": y}
                    q = gb.group_contrast(x, ys, SEED_RESAMPLE if len(ys) > 1 else None)
                    self.out["contrasts"].append(M.add_labels({**hd, "fallback_folds_x": fb[x], "fallback_folds_y": float(np.mean([fb[k] for k in ys])), **q}, self.lab.margin))
                    if self.lab.name == "new" and sub != M.NOKG_TURNS and y in (c, FAMILY[c][1]):
                        for g in genres:
                            self.out["rescored"].append(M.add_labels({**hd, "analysis": g, "how": "rescored", **gb.rescored(x, ys, M.dropped(g))}, self.lab.margin))
                if dense:
                    self.placebo_change(rows)

    def placebo_change(self, rows):
        """How much each placebo changes, on inputs and on displayed lists at KG's own settings (Section 7)."""
        T, sel = [A.reduce_pool(t, self.S) for t in self.turns(ALL)], pd.DataFrame(self.selected)
        for c, (kg, sh, _) in FAMILY.items():
            q = sel[(sel.turns == ALL) & (sel.r == M.R_PRIMARY) & (sel.system == kg)].sort_values("fold")
            gr = M.grid(kg, self.cfg)
            picks = [None if f else gr.index((o, l)) for f, o, l in zip(q.fallback_backbone, q.omega, q.strength)]
            for p in (sh, M.RSSA) if c == M.RS else (sh,):
                acc, disp, turn = [], [], []
                for s in self.cfg["seeds"]:
                    ch = [(t.lev[t.comp], (A.shuffled_kappa(t, s, self.b, p == M.RSSA) != t.kappa)[t.comp]) for t in T]
                    lv, cg = np.concatenate([v[0] for v in ch]), np.concatenate([v[1] for v in ch])
                    acc.append([cg[lv == i].mean() for i in range(3)] + [cg.mean()])
                    turn.append(np.mean([v[1].any() for v in ch]))
                    disp.append(A.display_change(T, list(self.cat[rows[kg]]), list(self.cat[self.rows("main", ALL, p, s, picks)]), self.S))
                m = np.mean(acc, axis=0)
                self.out["change"].append({"backbone": self.b, "controller": c, "placebo": p, **{f"candidates_changed_{k}": v for k, v in zip(("L1", "L2", "L3", "all"), m)},
                                           "turns_changed": np.mean(turn), "display_change_at_KG_settings": np.mean(disp), "too_weak_if_interval_includes_0": bool(np.mean(disp) < 0.10)})

    def save_lists(self, folder):
        """Displayed rows and exposure vectors of the four controller arms and the backbone, for 23.14."""
        sha = {}
        for sub in self.sets:
            for s in (*M.ARMS, M.BB) if sub != M.NOKG_TURNS else ():
                f = folder / f"{self.b}_{sub}_{s.replace(' ', '_')}.npz"
                np.savez_compressed(f, V=self.V["main", sub, s, 0], sids=np.array([t.sid for t in self.turns(sub)]), grid=np.array(M.grid(s, self.cfg)),
                                    **{f"L{j}": l for j, l in enumerate(self.L["main", sub, s, 0])})
                sha[f.name] = X.sha256(f)
        return sha


def decisions(C, margin):
    """Holm over the four contrasts of each controller, per r and set of turns, then the ordered rule."""
    prim, dec = [], []
    get = lambda b, sub, r, c, y: C[(C.backbone == b) & (C.turns == sub) & (C.r == r) & (C.controller == c) & (C.y == y)].iloc[0].to_dict()
    plans = [(ALL, r, 0) for r in M.R_ALL] + [(ALL, M.R_PRIMARY, 2), (M.NOKG_TURNS, M.R_PRIMARY, 0)] + [(M.NEAR, r, 0) for r in M.R_ALL]
    for c, (_, sh, ds) in FAMILY.items():
        for sub, r, d in plans:
            subs = {b: sub if not (sub == M.NEAR and b == "KGSF") else ALL for b in A.BACKBONES}     # KGSF has no near-flat turns
            rows = [get(b, subs[b], r, c, y) for b in A.BACKBONES for y in (ds if d else c, sh)]
            for q, p in zip(rows, A.holm([q["p_raw"] for q in rows])):
                q["p_holm"] = p
            name = ("no KG with dense grid" if d else sub)
            for i, b in enumerate(A.BACKBONES):
                lab, chk = M.decide(rows[2 * i], rows[2 * i + 1], margin)
                dec.append({"controller": c, "analysis": name, "r": r, "status": "primary" if (name, r) == (ALL, M.R_PRIMARY) else "secondary", "backbone": b, **chk, "outcome": lab})
            prim += [{"analysis": name, **q} for q in rows]
    return pd.DataFrame(prim), pd.DataFrame(dec)


def reproduce(st):
    """Old labels, grid and margin: per-fold values and contrasts must equal the saved 23.10 and 23.11 files."""
    rt = {"float_precision": "round_trip"}
    F, n = st.settings()[0], {}
    S10 = pd.read_csv(SAVED / "all_settings_by_fold.csv", **rt).rename(columns={"arm": "system", "lambda": "strength"})
    S10 = S10[S10.backbone == st.b]
    F10 = F[F.system.isin(NAME_2310)].assign(system=lambda d: d.system.map(NAME_2310))
    keys = ["turns", "system", "seed", "fold", "omega", "strength"]
    cols = [c for c in S10.columns if c[:2] in ("F_", "me", "wo", "co") or c in (*M.UT, "pairs")]
    n["23.10 per-fold rows"] = M.same_values(F10, S10, keys, cols, "23.10 settings")
    S11 = pd.read_csv(ROOT / "results_revised_23/experiment_23_11_tradeoff/all_settings_by_fold.csv", **rt)
    S11 = S11[(S11.backbone == st.b) & (S11.system == M.CFSH)]
    n["23.11 placebo rows"] = M.same_values(F, S11, keys, [*cols, "labelled_exposure_share"], "23.11 placebo")
    C = pd.DataFrame(st.out["contrasts"])
    C = C[C.controller == M.RS].assign(contrast=lambda d: d.x.map(NAME_2310) + " - " + d.y.map(NAME_2310))
    s = pd.concat([pd.read_csv(SAVED / f"{f}.csv", **rt) for f in ("secondary_contrasts", "sensitivity")], ignore_index=True)
    s = s[(s.backbone == st.b) & s.contrast.isin(set(C.contrast))]
    s["turns"] = s.analysis.where(s.analysis.isin([M.NEAR, M.NOKG_TURNS]), ALL)
    s["r"] = [0.97 if a in ("primary", M.NEAR, M.NOKG_TURNS) else float(a[2:]) if a.startswith("r=") else np.nan for a in s.analysis]
    s = s[s.r.notna()]
    num = ["F_x_n5", "F_y_n5", "d_F_n5", "d_F_n5_lo", "d_F_n5_hi", "d_F_n3", "d_F_n3_lo", "p_raw", "d_Recall@10", "d_Recall@10_lo", "d_Recall@10_hi", "d_F_n5_boot_mean"]
    n["23.10 contrasts"] = M.same_values(C, s, ["turns", "r", "contrast"], num, "23.10 contrasts", 1e-9)
    p = pd.read_csv(ROOT / "results_revised_23/experiment_23_11_tradeoff/placebo_catfairco.csv", **rt)
    p = p[p.backbone == st.b]
    p["contrast"] = p.contrast.str.replace(r"#\d+", "", regex=True)
    D = pd.DataFrame(st.out["contrasts"])
    n["23.11 placebo contrasts (points; other bootstrap seed)"] = M.same_values(D, p, ["turns", "r", "contrast"], ["F_x_n5", "F_y_n5", "d_F_n5", "d_Recall@10"], "23.11 placebo contrasts", 1e-9)
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--lists", type=Path, default=LISTS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--reproduce-old", action="store_true")
    a = ap.parse_args()
    test = a.smoke or a.reproduce_old
    if a.out.exists() or a.lists.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out} or {a.lists}")
    if test and (a.out == OUT or a.lists == LISTS):
        raise ValueError("--smoke and --reproduce-old need their own --out and --lists")
    t0, info = time.time(), amendment_info()
    L = M.load_labels("old" if a.reproduce_old else "new")
    cfg = M.config(L.name, a.smoke)
    a.out.mkdir(parents=True); a.lists.mkdir(parents=True)
    sys.stdout = tee = E10.Tee(a.out / "console_output.log")
    print("amendment", info, "\nEXPLORATORY development run, labels:", L.name, "margin:", L.margin)
    studies, sha = [], {}
    for b in A.BACKBONES:
        st = Ablation(b, L, cfg, (ALL, M.NOKG_TURNS, M.NEAR), a.smoke)
        st.execute(task_list(st), a.workers)
        t1 = time.time()
        st.run()
        sha.update(st.save_lists(a.lists))
        st.per_fold = st.settings()[0]
        print(f"{b}: turns {len(st.full)}, targets {st.counts}, passes {st.passes}, grid {st.t_run:.0f} s, analysis {time.time() - t1:.0f} s", flush=True)
        if a.smoke:
            print(f"{b}: {M.pool_checks(st, [(c, o, l) for c in (M.RSKG, M.CFKG) for o, l in ((1.0, .01), (1.0, 4.), (.5, 32.), (0., 256.))])} pool checks passed")
            t2 = time.time()
            full = [A.reduce_pool(t, L.S) for t in A.load_turns(b, L.S)]
            t3 = time.time()
            for c in ("ratio", "fairco"):
                A.fold_vector(full, A.run_lists(full, L.S, c, .5, 4.0), L.S, L.S3)
            print(f"{b}: loading {t3 - t2:.0f} s, one full pass {(time.time() - t3) / 2:.2f} s, pool size {np.mean([len(t.ids) for t in full]):.0f}")
        if a.reproduce_old:
            print(f"{b} equals the saved files:", reproduce(st), flush=True)
        studies.append(st)
    flat = lambda k: pd.DataFrame([r for st in studies for r in st.out[k]])
    cat = lambda k: pd.concat([x for st in studies for x in st.out[k]], ignore_index=True)
    C = flat("contrasts")
    P, D = decisions(C, L.margin)
    if a.reproduce_old:
        s = pd.read_csv(SAVED / "decision.csv")
        q = D[(D.controller == M.RS) & (D.r == .97)].set_index(["analysis", "backbone"]).outcome
        for old, new in (("primary", ALL), ("primary with NoKG-dense", "no KG with dense grid"), (M.NOKG_TURNS, M.NOKG_TURNS), (M.NEAR, M.NEAR)):
            for r in s[s.analysis == old].itertuples():
                assert q[new, r.backbone] == r.outcome, (old, r.backbone)
        h = pd.read_csv(SAVED / "primary_contrasts.csv", float_precision="round_trip")
        m = P[(P.controller == M.RS) & (P.analysis == ALL) & (P.r == .97)]
        assert np.allclose(m.p_holm.to_numpy(), h.p_holm.to_numpy(), atol=1e-12)
        print("decisions and Holm p-values equal to 23.10")
    pr = (P.analysis == ALL) & (P.r == M.R_PRIMARY)
    sens = C.turns.eq(M.NOKG_TURNS) | C.y.isin([M.RSD, M.CFD])
    files = {"all_settings_by_fold": pd.concat([st.per_fold for st in studies], ignore_index=True), "selected_settings": pd.DataFrame([r for st in studies for r in st.selected]),
             "main_table": cat("tables"), "main_table_by_fold": cat("by_fold"), "primary_contrasts": P[pr], "secondary_contrasts": C[~sens], "sensitivity": P[~pr], "decision": D,
             "placebo_by_seed": cat("seeds"), "placebo_change_rates": flat("change"), "sensitivity_genres_rescored": flat("rescored")}
    for k, v in files.items():
        v.to_csv(a.out / f"{k}.csv", index=False)
    mt = files["main_table"]
    (a.out / "tables.tex").write_text(
        E10.tex(mt[(mt.r == .97) & (mt.turns != M.NOKG_TURNS)], {"backbone": "Backbone", "system": "System", "turns": "Turns", "F_shared": "$F$ shared", "F_n5": "$F$ own", "covered_n5": "Cat.", "Recall@10": "R@10", "NDCG@10": "N@10",
                "MRR@10": "MRR@10", "Recall@10_retention": "R ret.", "NDCG@10_retention": "N ret."}, "Graph ablation with MovieLens labels at $r=.97$ (exploratory, development data).", "tab:2313main") +
        E10.tex(files["primary_contrasts"], {"backbone": "Backbone", "contrast": "Contrast", "d_F_n5": r"$\Delta F$", "d_F_n5_lo": "low", "d_F_n5_hi": "high", "p_raw": "$p$", "p_holm": "$p$ Holm",
                "d_Recall@10": r"$\Delta$R@10", "d_Recall@10_lo": "low", "d_Recall@10_hi": "high"}, "Graph contrasts, Holm within each controller; negative $\\Delta F$ favours the graph.", "tab:2313prim"), encoding="utf-8")
    if test:
        print("test run finished, rows:", {k: len(v) for k, v in files.items()})
    else:
        pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 400, "display.float_format", "{:.4f}".format)
        print("\nDECISION\n", D.to_string(index=False))
        keep = ["backbone", "turns", "r", "contrast", "F_x_n5", "F_y_n5", "shared_n5", "d_F_n5", "d_F_n5_lo", "d_F_n5_hi", "p_raw", "d_Recall@10", "d_Recall@10_lo", "d_Recall@10_hi", "label_F", "label_Recall"]
        print("\nPRIMARY\n", files["primary_contrasts"][[*keep, "p_holm"]].to_string(index=False))
        print("\nALL CONTRASTS\n", C[keep].to_string(index=False))
        print("\nPLACEBO CHANGE\n", files["placebo_change_rates"].to_string(index=False))
    X.write_manifest(a.out, "23.13_kg_ablation_movielens", Path(__file__), {
        "amendment": info, "exploratory": True, "smoke": a.smoke, "reproduce_old": a.reproduce_old, "labels": L.name, "label_file_sha256": L.sha256,
        "split_scored": "validation warm + tune only", "heldout_loaded": False, "test_loaded": False, "config": {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()},
        "folds": A.N_FOLDS, "fold_seed": A.FOLD_SEED, "bootstrap_seed": SEED_BOOT, "placebo_seed_resampling_seed": SEED_RESAMPLE, "retention": list(M.R_ALL), "F_margin": L.margin,
        "recall_margin": A.RECALL_MARGIN, "near_flat_std": A.FLAT_STD, "targets": {st.b: st.counts for st in studies}, "local_lists_sha256": sha,
        "kbrd_inputs_sha256": {k: X.sha256(v) for k, v in KB.KBRD_PATHS.items()}, "workers": a.workers, "passes": {st.b: st.passes for st in studies}, "deviations": [], "runtime_s": round(time.time() - t0, 1)})
    print(f"runtime {time.time() - t0:.0f} s, output {a.out}")
    tee.flush()


if __name__ == "__main__":
    main()
