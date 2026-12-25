"""Paired conversation-cluster bootstrap for F(L) and utility on fixed displayed lists.

Lists are held fixed (the controller is not re-run). Each replicate resamples conversations
with replacement, using the same draw for every system, and recomputes:
    F(L) on C_L+ and the common-set % reduction vs A0 from re-weighted cell exposure;
    Recall/NDCG/MRR@10 as pair-weighted means.
"""
from __future__ import annotations

import numpy as np

from .metrics import W, pair_utility


def conversation_aggregates(turns, lists, S_list):
    """Per-conversation cell exposure (one matrix per structure) and utility sums."""
    convs = sorted({t.conv for t in turns})
    ci = {c: j for j, c in enumerate(convs)}
    E = [np.zeros((len(convs), S.n_cells)) for S in S_list]
    U = np.zeros((len(convs), 4))  # hits, ndcg, rr, pairs
    for t, lst in zip(turns, lists):
        j = ci[t.conv]
        rows = np.array([S_list[0].row_of[int(m)] for m in lst])
        for s, S in enumerate(S_list):
            E[s][j] += W[: len(rows)] @ S.B[rows]
        for tgt in t.targets:
            h, n, r = pair_utility(lst, tgt)
            U[j] += (h, n, r, 1.0)
    return convs, E, U


def _F_terms(Erep, S):
    """Vectorised D_c over replicates: returns (D [reps x categories], in_C_L_plus mask)."""
    reps = Erep.shape[0]
    nc = len(S.categories)
    D = np.full((reps, nc), np.nan)
    inC = np.zeros((reps, nc), dtype=bool)
    for k in range(nc):
        idx = np.flatnonzero(S.cell_cat == k)
        Ec = Erep[:, idx].sum(axis=1)
        ok = Ec > 0
        e = np.divide(Erep[:, idx], Ec[:, None], out=np.zeros((reps, len(idx))), where=ok[:, None])
        D[ok, k] = np.sum((e[ok] - S.m[idx]) ** 2 / S.m[idx], axis=1)
        inC[:, k] = ok
    return D, inC


def paired_bootstrap(aggs: dict, base: str, S_list, reps: int = 2000, seed: int = 2302):
    """aggs[name] = (E list, U). Returns {name: {metric: (lo, hi)}} percentile 95% CIs."""
    n = next(iter(aggs.values()))[1].shape[0]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(reps, n))
    counts = np.zeros((reps, n))
    np.add.at(counts, (np.repeat(np.arange(reps), n), draws.ravel()), 1.0)
    out = {}
    base_terms = [_F_terms(counts @ aggs[base][0][s], S) for s, S in enumerate(S_list)]
    Ub = counts @ aggs[base][1]
    for name, (E, U) in aggs.items():
        res = {}
        Ur = counts @ U
        for mi, mname in enumerate(("Recall@10", "NDCG@10", "MRR@10")):
            v = Ur[:, mi] / Ur[:, 3]
            dv = v - Ub[:, mi] / Ub[:, 3]
            res[mname] = np.percentile(v, [2.5, 97.5])
            res[f"d_{mname}"] = np.percentile(dv, [2.5, 97.5])
        for s, S in enumerate(S_list):
            D, inC = _F_terms(counts @ E[s], S)
            D0, inC0 = base_terms[s]
            F = np.nanmean(np.where(inC, D, np.nan), axis=1)
            com = inC & inC0
            f1 = np.nanmean(np.where(com, D, np.nan), axis=1)
            f0 = np.nanmean(np.where(com, D0, np.nan), axis=1)
            tag = f"S3_n{S.n_min}"
            res[f"F_{tag}"] = np.nanpercentile(F, [2.5, 97.5])
            res[f"reduction_pct_{tag}"] = np.nanpercentile(100 * (f0 - f1) / f0, [2.5, 97.5])
        out[name] = res
    return out
