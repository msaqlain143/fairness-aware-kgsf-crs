"""23.17 / 23.18 helpers: rank-matched kappa placebo (additive module).

Implements docs/AMENDMENT_3_RANK_MATCHED_PLACEBO.md (Section 17). Folds, grids, selection, bootstrap,
labels and margins come unchanged from ablation_2310, tradeoff_2311 and movielens_2313.
"""
from __future__ import annotations

import copy
import subprocess
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import ablation_2310 as A, experiment as X, movielens_2313 as M, tradeoff_2311 as T

AMENDMENT = "docs/AMENDMENT_3_RANK_MATCHED_PLACEBO.md"
BIN_EDGES = (50, 100, 200, 500)                       # bins 1-50, 51-100, 101-200, 201-500
RSRM, CFRM = "Relative shortfall + KG-rank-matched", "Cat-FairCo + KG-rank-matched"
FAMILY = {M.RS: (M.RSKG, RSRM), M.CF: (M.CFKG, CFRM)}  # controller: (KG, rank-matched placebo)
WEAK_DISPLAY_CHANGE = 0.10                            # Section 7
R_NOT, R_RANK, R_UNRES = "Not explained by backbone rank", "Explained by rank, not by dialogue evidence", "Unresolved"


def amendment_info() -> dict:
    run = lambda *a: subprocess.run(["git", *a], cwd=X.ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if run("status", "--porcelain", "--", AMENDMENT):
        raise RuntimeError("the amendment differs from its committed version")
    return {"path": AMENDMENT, "commit": run("log", "-1", "--format=%H", "--", AMENDMENT), "sha256": X.sha256(X.ROOT / AMENDMENT)}


# ----------------------------------------------------------------------------- placebo (17.2)
def add_rank_bins(reduced, full):
    """Backbone rank (position in the full Top-500, from 1) and bin of every candidate of a reduced pool."""
    pos = np.flatnonzero(np.isin(full.ids, reduced.ids))
    if not np.array_equal(full.ids[pos], reduced.ids) or len(full.ids) > BIN_EDGES[-1]:
        raise ValueError("pool order or depth not as expected")
    reduced.brank = pos + 1
    reduced.bin = np.searchsorted(BIN_EDGES, reduced.brank)
    return reduced


def reduced_turns(full, S) -> list:
    return [add_rank_bins(A.reduce_pool(t, S), t) for t in full]


def group_of(t) -> np.ndarray:
    """Group (level x bin) of each comparable-cell candidate, -1 for the others."""
    return np.where(t.comp, t.lev * len(BIN_EDGES) + t.bin, -1)


def rank_matched_kappa(t, seed: int, backbone: str) -> np.ndarray:
    """kappa permuted among comparable-cell candidates of the same turn, level and rank bin."""
    rng = np.random.default_rng([seed, A.BACKBONES.index(backbone), int(t.sid), 2])
    out, g = t.kappa.copy(), group_of(t)
    for k in range(3 * len(BIN_EDGES)):
        ix = np.flatnonzero(g == k)
        out[ix] = t.kappa[ix][rng.permutation(len(ix))]
    return out


# ----------------------------------------------------------------------------- remaining link to rank
def _corr(x, y) -> float:
    x, y = x - x.mean(), y - y.mean()
    d = np.sqrt((x @ x) * (y @ y))
    return float(x @ y / d) if d > 1e-9 else np.nan


def rank_correlations(t, kappa) -> tuple:
    """(total, within groups) correlation of kappa with the backbone rank; positive = better-ranked have higher kappa.

    total: Spearman over comparable-cell candidates, as in 23.13b. within: the same ranks centred in
    each group of level and bin. Turns with fewer than 5 candidates with kappa > 0 give NaN.
    """
    c = t.comp
    if (t.kappa[c] > 0).sum() < 5:
        return np.nan, np.nan
    k, r = (pd.Series(v).rank().to_numpy() for v in (kappa[c], -t.brank[c]))
    g = np.unique(group_of(t)[c], return_inverse=True)[1]
    centre = lambda v: v - (np.bincount(g, v) / np.bincount(g))[g]
    return _corr(k, r), _corr(centre(k), centre(r))


# ----------------------------------------------------------------------------- reading (17.2)
def reading(row: dict, display_change: float, margin: float) -> str:
    """Fixed reading of one contrast KG - placebo; the row needs p_holm. Recall@10 is not used."""
    if row["d_F_n5"] <= -margin and row["d_F_n5_hi"] < 0 and row["p_holm"] < 0.05:
        return R_NOT
    tie = -margin < row["d_F_n5_lo"] and row["d_F_n5_hi"] < margin
    return R_RANK if tie and display_change >= WEAK_DISPLAY_CHANGE else R_UNRES


# ----------------------------------------------------------------------------- workers
_G = {}


def _init(backbone, full, S, S3, G, sets, cfg):
    _G.update(b=backbone, S=S, S3=S3, G=G, sets=sets, cfg=cfg, pool=reduced_turns(full, S))


def run_task(task):
    """All settings of one placebo seed on every fold, as movielens_2313.run_task."""
    _, sub, system, seed = task
    S, S3, cp = _G["S"], _G["S3"], []
    for t in _G["pool"]:
        c = copy.copy(t)
        c.kappa = rank_matched_kappa(t, seed, _G["b"])
        cp.append(c)
    folds, gr = [[cp[i] for i in f] for f in _G["sets"][sub]], M.grid(system, _G["cfg"])
    V = np.zeros((len(gr), len(folds), S.n_cells + S3.n_cells + 4))
    L = [np.zeros((len(gr), len(f), A.K), dtype=np.int16) for f in folds]
    for i, (o, l) in enumerate(gr):
        for j, f in enumerate(folds):
            res = T.run_system(system, f, S, _G["G"], o, l)
            V[i, j], L[j][i] = A.fold_vector(f, res, S, S3), np.stack(res.rows)
    return task, V, L


def execute(st, tasks, workers):
    """Placebo runs of one Study."""
    t0 = time.time()
    with Pool(workers, _init, (st.b, st.full, st.S, st.S3, st.lab.G, st.sets, st.cfg)) as pool:
        for task, V, L in pool.imap_unordered(run_task, tasks):
            st.V[task], st.L[task] = V, L
    st.passes += sum(len(M.grid(s, st.cfg)) for _, _, s, _ in tasks)
    st.t_run += time.time() - t0
