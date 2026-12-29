"""23.13 / 23.14 helpers: repeating 23.10 and 23.11 with MovieLens genre labels (additive module).

Implements docs/AMENDMENT_2_NEW_LABELS.md (Section 16 of the protocol). Controllers, folds, selection,
placebos, bootstrap and labels come from ablation_2310 and tradeoff_2311, which stay unchanged and keep
the old margin of 0.15; this module passes its own margin instead.

The configuration "old" (568 labels, old grids, old margin) exists only to reproduce 23.10 and 23.11.
"""
from __future__ import annotations

import copy
import gzip
import time
import warnings
from dataclasses import dataclass, replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import ablation_2310 as A, data, groups, heldout_2308 as H, tradeoff_2311 as T
from . import experiment as X
from .targets_2310 import dedupe_targets, target_counts

ROOT = data.ROOT
LABEL_FILE = ROOT / "results_revised_23/phase_3B_local/matched_labels_movielens.csv"
LABEL_SHA256 = "3bc1661a85b2e69d3239147a915c2a7c5f1b9bccae9b0cefc76d55deb9214445"
IMDB_FILE = ROOT / "external_validation/imdb/title.basics.tsv.gz"

LAMS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3) + A.LAMS                         # 26 values (16.5)
LAMS_DENSE = tuple(float(v) for v in np.geomspace(0.005, 512.0, 104))
GAMMAS = (0.005, 0.01, 0.02) + T.GAMMAS                                          # 13 values
SET_A = ("Thriller", "Mystery", "Musical", "Film-Noir")
SET_B = ("Mystery", "Thriller", "Film-Noir", "Fantasy", "War", "Children", "Musical")
R_ALL, R_PRIMARY = (0.99, 0.98, 0.97, 0.95), 0.97
NEAR, NOKG_TURNS = "near_flat_removed", "no_kg_turns_removed"
UT = ("Recall@10", "NDCG@10", "MRR@10")

BB, RS, RSKG, CF, CFKG = T.BB, T.RS, T.RSKG, T.CF, T.CFKG
RSSH, RSSA, CFSH = "Relative shortfall + KG-shuffled", "Relative shortfall + KG-shuffled-all", T.CFSH
RSD, CFD = "Relative shortfall (dense grid)", "Cat-FairCo (dense grid)"
ARMS = (RS, RSKG, CF, CFKG)


# ----------------------------------------------------------------------------- labels and structures (16.2, 16.9)
@dataclass
class Labels:
    name: str
    cats: dict
    S: groups.Structure
    S3: groups.Structure
    G: groups.GlobalStructure
    margin: float
    sha256: str | None
    catalog: list
    freq: dict

    def variant(self, cats) -> groups.Structure:
        return groups.build_structure(self.catalog, self.freq, cats, "S3", 5)


def smallest_cells(S) -> np.ndarray:
    """Smallest cell of every category; a tie goes to the more popular level (16.14)."""
    return np.array([min(np.flatnonzero(S.cell_cat == c), key=lambda k: (S.M[k], -S.cells[k][1])) for c in range(len(S.categories))])


def load_labels(name: str) -> Labels:
    catalog, freq, old = groups.load_catalog(data.PATHS["catalog"], data.PATHS["profiles"])
    G = groups.build_global_structure(catalog, freq, "S3")
    if name == "old":
        S, S3 = A.load_structures()
        return Labels(name, old, S, S3, G, 0.15, None, catalog, freq)
    sha = X.sha256(LABEL_FILE)
    if sha != LABEL_SHA256:
        raise ValueError(f"label file changed: {sha}")
    d = pd.read_csv(LABEL_FILE, keep_default_na=False)
    if sorted(d.movie) != catalog:
        raise ValueError("label file does not cover the catalogue")
    cats = {int(m): (g.split("|") if g else []) for m, g in zip(d.movie, d.genres)}
    S, S3 = (groups.build_structure(catalog, freq, cats, "S3", n) for n in (5, 3))
    small = [S.cells[k] for k in smallest_cells(S)]
    if (sum(map(bool, cats.values())), len(S.categories), S.n_cells, len(S3.categories), S3.n_cells) != (5250, 18, 53, 18, 54) \
            or sum(p == 2 for _, p in small) != 17 or ("Film-Noir", 1) not in small:
        raise ValueError("structure counts differ from Amendment 2, Section 16.2")
    return Labels(name, cats, S, S3, G, 0.06, sha, catalog, freq)


def without(cats: dict, drop) -> dict:
    drop = set(drop)
    return {m: [g for g in v if g not in drop] for m, v in cats.items()}


def level_coverage(L: Labels) -> np.ndarray:
    """Share of the catalogue movies of each level that have a genre."""
    has = np.array([bool(L.cats[m]) for m in L.catalog])
    return np.array([has[L.S.level == p].mean() for p in range(3)])


def coverage_corrected(S, cov) -> groups.Structure:
    """Group sizes divided by the label coverage of their level; same cells and members (16.9, 16.14)."""
    M = S.M / np.asarray(cov)[[p for _, p in S.cells]]
    return replace(S, M=M, m=M / np.bincount(S.cell_cat, weights=M)[S.cell_cat])


def imdb_cats(L: Labels) -> dict:
    """IMDb genres of the movies matched to IMDb under the same rule. Not saved."""
    d = pd.read_csv(LABEL_FILE, keep_default_na=False)
    want = set(d.imdb_id) - {""}
    gen = {}
    with gzip.open(IMDB_FILE, "rt", encoding="utf-8", newline="") as f:
        for line in f:
            i = line.find("\t")
            if line[:i] in want:
                g = line.rstrip("\r\n").split("\t")[8]
                gen[line[:i]] = [] if g == r"\N" else g.split(",")
    if set(gen) != want:
        raise ValueError("IMDb ids missing from the source file")
    return {int(m): gen.get(i, []) for m, i in zip(d.movie, d.imdb_id)}


def variants(L: Labels) -> dict:
    """Structures of Section 16.9 in which selection and evaluation are repeated."""
    out = {"coverage_corrected": coverage_corrected(L.S, level_coverage(L)), "imdb": L.variant(imdb_cats(L))}
    out.update({f"without {g}": L.variant(without(L.cats, [g])) for g in L.S.categories})
    out["without set A"], out["without set B"] = (L.variant(without(L.cats, s)) for s in (SET_A, SET_B))
    a, b = out["without set A"], out["without set B"]
    if (len(a.categories), a.n_cells, len(b.categories), b.n_cells) != (14, 42, 11, 33):
        raise ValueError("joint-set structures differ from Section 16.9")
    return out


def dropped(variant: str) -> tuple:
    """Genres left out in a genre-check variant."""
    return SET_A if variant == "without set A" else SET_B if variant == "without set B" else (variant.removeprefix("without "),)


# ----------------------------------------------------------------------------- configuration
def config(labels: str, smoke: bool) -> dict:
    if smoke:
        return {"lams": (0.01, 1.0, 16.0), "dense": (0.05, 2.0, 32.0), "omegas": (0.0, 0.5), "gammas": (0.01, 0.4), "seeds": (1, 2), "reps": 100}
    base = {"omegas": A.OMEGAS, "seeds": tuple(range(1, 21)), "reps": 2000}
    if labels == "old":
        return {"lams": A.LAMS, "dense": A.LAMS_DENSE, "gammas": T.GAMMAS, **base}
    return {"lams": LAMS, "dense": LAMS_DENSE, "gammas": GAMMAS, **base}


def grid(system: str, cfg: dict) -> list:
    """[(omega, strength)] of one system; strength is lambda or gamma."""
    if system == BB:
        return [(1.0, 0.0)]
    if system in (T.XC, T.XP):
        return [(1.0, g) for g in cfg["gammas"]]
    if system in (RSD, CFD):
        return [(1.0, l) for l in cfg["dense"]]
    return [(o, l) for o in (cfg["omegas"] if "KG" in system else (1.0,)) for l in cfg["lams"]]


# ----------------------------------------------------------------------------- workers
_G = {}


def _init(backbone, full, structs, G, sets, cfg):
    _G.update(b=backbone, full=full, structs=structs, G=G, sets=sets, cfg=cfg, pools={})


def run_task(task):
    """All settings of one system on every fold: (task, V [settings x folds x dims], [rows per fold])."""
    var, sub, system, seed = task
    S, S3 = _G["structs"][var]
    if var not in _G["pools"]:
        _G["pools"] = {var: [T.prepare(t, S, _G["G"]) for t in _G["full"]]}          # keep one variant in memory
    P, k = _G["pools"][var], 1 if system in T.LEVEL_LAYOUT else 0
    folds = [[P[i][k] for i in f] for f in _G["sets"][sub]]
    if seed:
        folds = [A.with_kappa(f, seed, _G["b"], system == RSSA) for f in folds]
    gr = grid(system, _G["cfg"])
    V = np.zeros((len(gr), len(folds), S.n_cells + S3.n_cells + 4))
    L = [np.zeros((len(gr), len(f), A.K), dtype=np.int16) for f in folds]
    for i, (o, l) in enumerate(gr):
        for j, f in enumerate(folds):
            res = T.run_system(system, f, S, _G["G"], o, l)
            V[i, j], L[j][i] = A.fold_vector(f, res, S, S3), np.stack(res.rows)
    return task, V, L


# ----------------------------------------------------------------------------- inference
class Boot(T.TradeoffBootstrap):
    """TradeoffBootstrap (same draws) with F on a subset of genres and the tie rule of 16.14."""

    def rescored(self, x: str, ys, drop) -> dict:
        """X minus the mean over ys on fixed lists, without the genres in `drop` (16.14)."""
        ys = [ys] if isinstance(ys, str) else list(ys)
        keep = np.array([c not in set(drop) for c in self.S_list[0].categories])
        val = {}
        for mode in ("point", "boot"):
            tx = self._stats(x, mode)[1][0]
            ty = [self._stats(y, mode)[1][0] for y in ys]
            sh = np.logical_and.reduce([tx[2]] + [t[2] for t in ty]) & keep
            val[mode] = sh, H._shared_mean(tx[0], sh), np.mean([H._shared_mean(t[0], sh) for t in ty], axis=0)
        sh, fx, fy = val["point"]
        d = val["boot"][1] - val["boot"][2]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        return {"n_comparators": len(ys), "F_x_n5": fx[0], "F_y_n5": fy[0], "shared_n5": int(sh.sum()), "d_F_n5": fx[0] - fy[0], "d_F_n5_lo": lo, "d_F_n5_hi": hi,
                "p_raw": A.bootstrap_p(d)}

    def theta_contrast(self, x: str, y: str) -> list:
        rows = super().theta_contrast(x, y)
        S, sm = self.S_list[0], smallest_cells(self.S_list[0])
        if np.array_equal(sm, T.smallest_cells(S)):
            return rows
        lev, keep = np.array([p for _, p in S.cells]), [r for r in rows if not r["metric"].startswith("theta_smallest")]
        val = {}
        for mode in ("point", "boot"):
            sh = self._stats(x, mode)[1][0][2] & self._stats(y, mode)[1][0][2]
            val[mode] = [np.where(sh[:, S.cell_cat], T.theta_cells(self.counts[mode] @ self.aggs[k][0][0], S), np.nan) for k in (x, y)]
        for name, cells in [("theta_smallest_cell", sm)] + [(f"theta_smallest_cell_L{p + 1}", sm[lev[sm] == p]) for p in np.unique(lev[sm])]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                (px, py), (bx, by) = ([np.nanmean(v[:, cells], axis=1) for v in val[m]] for m in ("point", "boot"))
            lo, hi = np.nanpercentile(bx - by, [2.5, 97.5])
            keep.append({"metric": name, "x": px[0], "y": py[0], "difference": px[0] - py[0], "lo": lo, "hi": hi})
        return keep


def add_labels(r: dict, margin: float) -> dict:
    """Labels of Section 15.3 with the margin of the configuration; Recall@10 only if present."""
    r["label_F"] = T.label(r["d_F_n5"], r["d_F_n5_lo"], r["d_F_n5_hi"], margin, True, r["F_x_n5"] < margin and r["F_y_n5"] < margin)
    if "d_Recall@10" in r:
        r["label_Recall"] = T.label(r["d_Recall@10"], r["d_Recall@10_lo"], r["d_Recall@10_hi"], A.RECALL_MARGIN, False)
    return r


def decide(nokg: dict, shuf: dict, margin: float) -> tuple:
    """Decision rule of Section 11 with the given F margin; each row needs p_holm."""
    rows = (nokg, shuf)
    chk = {
        "1_not_testable": bool(nokg["F_y_n5"] < margin or shuf["F_y_n5"] < margin),
        "2_supported": bool(all(r["p_holm"] < 0.05 and r["d_F_n5_hi"] < 0 and -r["d_F_n5"] >= margin
                                and r["d_Recall@10_lo"] > -A.RECALL_MARGIN for r in rows)),
        "3_no_meaningful_benefit": bool(all(-margin < r["d_F_n5_lo"] and r["d_F_n5_hi"] < margin for r in rows)),
    }
    for key, lab in (("1_not_testable", "Not testable at this margin"), ("2_supported", "Supported"), ("3_no_meaningful_benefit", "No meaningful benefit")):
        if chk[key]:
            return lab, chk
    return "Unresolved", chk


# ----------------------------------------------------------------------------- one backbone
class Study:
    """Turns, folds, runs, cross-fitted selection and tables of one backbone."""

    def __init__(self, backbone: str, L: Labels, cfg: dict, subsets, smoke: bool, structs: dict | None = None):
        self.b, self.lab, self.S, self.S3, self.cfg = backbone, L, L.S, L.S3, cfg
        self.structs = {"main": (L.S, L.S3), **{k: (s, s) for k, s in (structs or {}).items()}}
        self.cat = np.asarray(L.catalog)
        full = A.load_turns(backbone, L.S)
        if (len(full), len({t.conv for t in full})) != (1794, 707):
            raise ValueError("unexpected turn/conversation counts")
        self.fold_of = A.assign_folds(t.conv for t in full)
        saved = pd.read_csv(ROOT / "results_revised_23/experiment_23_10_kg_ablation/folds.csv")
        if dict(zip(saved.conv_id, saved.fold)) != self.fold_of:
            raise ValueError("folds differ from 23.10")
        if smoke:
            keep = {c for j in range(A.N_FOLDS) for c in sorted(c for c, f in self.fold_of.items() if f == j)[:15]}
            full = [t for t in full if t.conv in keep]
        self.counts = target_counts(full)
        self.full = dedupe_targets(full)
        for t, o in zip(self.full, full):
            t.listed = list(o.targets)
        rules = {"all": lambda t: True, NOKG_TURNS: lambda t: not t.no_kg}
        if any(t.flat for t in full):
            rules[NEAR] = lambda t: not t.flat
        self.sets = {k: [[i for i, t in enumerate(self.full) if self.fold_of[t.conv] == j and f(t)] for j in range(A.N_FOLDS)]
                     for k, f in rules.items() if k in subsets}
        self.labelled = {v: A.comparable(s, np.arange(len(self.cat))) for v, (s, _) in self.structs.items()}
        self.V, self.L, self.passes, self.t_run, self.selected = {}, {}, 0, 0.0, []

    def execute(self, tasks, workers):
        """Tasks (variant, subset, system, seed); grouped by variant so that workers rarely rebuild pools."""
        t0 = time.time()
        with Pool(workers, _init, (self.b, self.full, self.structs, self.lab.G, self.sets, self.cfg)) as pool:
            for task, V, L in pool.imap_unordered(run_task, tasks):
                self.V[task], self.L[task] = V, L
        self.passes += sum(len(grid(s, self.cfg)) for _, _, s, _ in tasks)
        self.t_run += time.time() - t0

    def turns(self, sub):
        return [self.full[i] for f in self.sets[sub] for i in f]

    def pick(self, var, sub, system, seed, r):
        """Setting chosen on four folds for the fifth; None = backbone."""
        V, V0, gr = self.V[var, sub, system, seed], self.V[var, sub, BB, 0], grid(system, self.cfg)
        om, st, out = [g[0] for g in gr], [g[1] for g in gr], []
        for j in range(A.N_FOLDS):
            rest = [k for k in range(A.N_FOLDS) if k != j]
            i = A.select(V[:, rest].sum(axis=1), V0[:, rest].sum(axis=1), om, st, *self.structs[var], r)
            out.append(i)
            self.selected.append({"backbone": self.b, "analysis": var, "turns": sub, "r": r, "system": system, "seed": seed, "fold": j,
                                  "omega": np.nan if i is None else om[i], "strength": 0.0 if i is None else st[i], "fallback_backbone": i is None,
                                  "strength_at_edge": i is not None and st[i] in (min(st), max(st)),
                                  "omega_at_edge": i is not None and len(set(om)) > 1 and om[i] in (min(om), max(om))})
        return out

    def rows(self, var, sub, system, seed, picks):
        """Displayed catalogue rows over the five evaluation folds, in the order of self.turns(sub)."""
        return np.concatenate([self.L[var, sub, BB, 0][j][0] if i is None else self.L[var, sub, system, seed][j][i] for j, i in enumerate(picks)])

    def select_all(self, var, sub, r, systems):
        """({name: rows}, {name: folds that fall back}); placebo names carry their seed."""
        rows, fb = {BB: self.rows(var, sub, BB, 0, [0] * A.N_FOLDS)}, {BB: 0}
        for s in systems:
            for seed in self.cfg["seeds"] if s in (RSSH, RSSA, CFSH) else (0,):
                p, key = self.pick(var, sub, s, seed, r), f"{s}#{seed}" if seed else s
                rows[key], fb[key] = self.rows(var, sub, s, seed, p), sum(i is None for i in p)
        return rows, fb

    def as_lists(self, rows):
        return {k: list(self.cat[v]) for k, v in rows.items()}

    def tables(self, head, turns, rows, fb, gb, var="main"):
        """(pooled, by fold): own and shared F, theta_min, utility, retention; means over placebo seeds."""
        S, S3 = self.structs[var]
        fold, convs = np.array([self.fold_of[t.conv] for t in turns]), sorted({t.conv for t in turns})
        convf, out = np.array([self.fold_of[c] for c in convs]), {}
        for scope in ("pooled", *range(A.N_FOLDS)):
            cm = np.ones(len(convf), bool) if scope == "pooled" else convf == scope
            tm = np.ones(len(turns), bool) if scope == "pooled" else fold == scope
            V = np.stack([np.concatenate([*(e[cm].sum(0) for e in E), U[cm].sum(0)]) for E, U in gb.aggs.values()])
            M = A.summarize(V, S, S3)
            D, _, C = H._cat_terms(V[:, :S.n_cells], S)
            sh = C.all(axis=0)
            names = list(gb.aggs)
            df = pd.DataFrame({"system": [k.split("#")[0] for k in names], "F_shared": D[:, sh].mean(axis=1) if sh.any() else np.nan, "shared_categories": int(sh.sum()), **M,
                               **{f"{u}_retention": M[u] / M[u][0] for u in UT},
                               "labelled_exposure_share": [(self.labelled[var][rows[k][tm]] @ A.W).mean() / A.W.sum() for k in names], "fallback_folds": [fb[k] for k in names]})
            if scope == "pooled":
                hit = {k: [(m in set(self.cat[l].tolist()), S.level[S.row_of[m]]) for t, l in zip(turns, rows[k]) for m in t.targets] for k in names}
                for p in range(3):
                    df[f"targets_L{p + 1}"], df[f"hits_L{p + 1}"] = [sum(v == p for _, v in hit[k]) for k in names], [sum(h for h, v in hit[k] if v == p) for k in names]
                df["Recall@10_old_count"] = [np.mean([m in set(self.cat[l].tolist()) for t, l in zip(turns, rows[k]) for m in t.listed]) for k in names]
            g = df.groupby("system", sort=False)
            t = g.mean().reset_index()
            t.insert(1, "runs", g.size().values)
            t["F_n5_sd_over_seeds"] = g.F_n5.std().values
            for c, v in reversed(list({**head, "scope": scope}.items())):
                t.insert(0, c, v)
            out[scope] = (t, df.assign(name=names, **head))
        return out["pooled"][0], pd.concat([out[j][0] for j in range(A.N_FOLDS)]), out["pooled"][1]

    def settings(self):
        """(per fold, pooled over folds) metrics of every setting that was run."""
        F, P = [], []
        for (var, sub, sysn, seed), V in self.V.items():
            S, S3 = self.structs[var]
            gr, lab = grid(sysn, self.cfg), self.labelled[var]
            N = np.stack([(lab[l] @ A.W).sum(axis=1) for l in self.L[var, sub, sysn, seed]], axis=1)
            n = np.array([len(f) for f in self.sets[sub]]) * A.W.sum()
            head = {"backbone": self.b, "analysis": var, "turns": sub, "system": sysn, "seed": seed, "omega": [g[0] for g in gr], "strength": [g[1] for g in gr]}
            for j in range(A.N_FOLDS):
                F.append(pd.DataFrame({**head, "fold": j, **A.summarize(V[:, j], S, S3), "pairs": V[:, j, -1], "labelled_exposure_share": N[:, j] / n[j]}))
            v, b = V.sum(axis=1), self.V[var, sub, BB, 0].sum(axis=1)
            m, b0 = A.summarize(v, S, S3), A.summarize(b, S, S3)
            P.append(pd.DataFrame({**head, **m, **{f"{u}_retention": m[u] / b0[u][0] for u in UT}, "coverage_ok": m["covered_n5"] >= b0["covered_n5"][0],
                                   "labelled_exposure_share": N.sum(axis=1) / n.sum()}))
        return pd.concat(F, ignore_index=True), pd.concat(P, ignore_index=True)


def pool_checks(st: Study, cases) -> int:
    """Reduced pools must give the lists of the full pools, on real turns."""
    S, G, full, k = st.S, st.lab.G, [], 0
    for t in st.full:
        f = copy.copy(t)
        f.sn = T._norm(t.score, "minmax")
        full.append(f)
    pools = [T.prepare(t, S, G) for t in st.full]
    for s, o, v in cases:
        red = T.run_system(s, [p[1 if s in T.LEVEL_LAYOUT else 0] for p in pools], S, G, o, v).lists
        ref = T.run_system(s, full, S, G, o, v).lists
        if not all(np.array_equal(a, b) for a, b in zip(red, ref)):
            raise AssertionError(f"reduced pool changes the lists: {s} {o} {v}")
        k += 1
    return k


def same_values(mine: pd.DataFrame, saved: pd.DataFrame, keys, cols, what: str, atol=1e-12) -> int:
    """Row-by-row equality after joining on keys; every saved row must be found."""
    m = saved[[*keys, *cols]].merge(mine[[*keys, *cols]], on=list(keys), how="left", suffixes=("_s", "_m"), indicator=True, validate="one_to_one")
    if len(m) != len(saved) or not (m._merge == "both").all():
        raise RuntimeError(f"{what}: rows missing")
    for c in cols:
        a, b = m[f"{c}_s"], m[f"{c}_m"]
        ok = np.allclose(a.to_numpy(float), b.to_numpy(float), rtol=0, atol=atol, equal_nan=True) if a.dtype.kind in "fiub" else (a.astype(str) == b.astype(str)).all()
        if not ok:
            raise RuntimeError(f"{what}: {c} differs from the saved value")
    return len(m)
