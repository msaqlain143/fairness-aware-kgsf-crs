"""23.06 tune-only helpers: warm+tune loading for K3 statistics and per-list xQuAD baselines.

Additive module: no existing revised_faircrs file is modified.

SPLIT LOCK: load_turns keeps only events of the requested validation splits (a subset of
{"warm", "tune"}; "heldout" is refused) right after reading the shared validation files.
Held-out and test turns are never built or scored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data, rerank
from .metrics import K


# ----------------------------------------------------------------------------- split-filtered loading
def load_turns(row_of: dict, splits=("warm", "tune")):
    splits = tuple(splits)
    if not set(splits) <= {"warm", "tune"}:
        raise PermissionError("23.06 lock: only the warm and tune validation splits may be loaded")
    man = pd.read_csv(data.guard(data.PATHS["val_manifest"]))
    warm, tune, _ = data.split_conversations(man.conv_id)
    keep = {"warm": warm, "tune": tune}
    lab = {c: s for s in splits for c in keep[s]}
    man = man[man.conv_id.isin(set(lab))]
    tg = data.group_turns(man)
    q = pd.read_csv(data.guard(data.PATHS["q_r0"]),
                    usecols=["event_id", "candidate_rank", "movie_id", "k_gsf_score",
                             "k_gsf_candidate_probability", "kg_rank", "kg_confidence", "q_ei"])
    q = q[q.event_id.isin(set(tg.first_event_id))].sort_values(["event_id", "candidate_rank"])
    pools = {eid: g for eid, g in q.groupby("event_id", sort=False)}
    turns = []
    for r in tg.itertuples(index=False):
        p = pools[int(r.first_event_id)]
        ids = p.movie_id.to_numpy(dtype=np.int64)
        t = data.Turn(int(r.source_record_index), int(r.conv_id), lab[int(r.conv_id)], ids,
                      np.array([row_of[int(i)] for i in ids]), p.k_gsf_score.to_numpy(float),
                      {"R0": p.q_ei.to_numpy(float), "soft": p.k_gsf_candidate_probability.to_numpy(float)},
                      [int(v) for v in r.targets], [int(e) for e in r.event_ids])
        t.kg_rank = p.kg_rank.to_numpy(int)
        t.kappa = p.kg_confidence.to_numpy(float)
        turns.append(t)
    return turns


# ----------------------------------------------------------------------------- statistics
def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def katz_rr_ci(a, n1, c, n2, z=1.959963984540054):
    """95% CI for the risk ratio (a/n1)/(c/n2) on the log scale (Katz); NaN if a cell is zero."""
    if min(a, c) == 0 or n1 == 0 or n2 == 0:
        return (np.nan, np.nan)
    rr = (a / n1) / (c / n2)
    se = np.sqrt(1 / a - 1 / n1 + 1 / c - 1 / n2)
    return (rr * np.exp(-z * se), rr * np.exp(z * se))


# ----------------------------------------------------------------------------- xQuAD (per list, non-amortised)
def _norm(sc, how):
    if how == "minmax":
        return (sc - sc.min()) / (sc.max() - sc.min()) if sc.max() > sc.min() else np.zeros_like(sc)
    e = np.exp(sc - sc.max())
    return e / e.sum()


def xquad_list(score_n, A, P, gamma, k=K):
    """Greedy xQuAD (Santos et al. 2010; popularity form of Abdollahpouri et al., FLAIRS 2019).

    score_n: normalised relevance per pool position. A: (n_pool x n_aspects) 0/1 aspect membership.
    P: aspect weights. Pick argmax (1-gamma) y~(i) + gamma * sum_a P(a) A[i,a] prod_{j in L} (1 - A[j,a]).
    Ties go to the original KGSF rank.
    """
    n = len(score_n)
    avail = np.ones(n, dtype=bool)
    uncovered = np.ones(A.shape[1])
    chosen = []
    pos = np.arange(n)
    for _ in range(min(k, n)):
        val = (1 - gamma) * score_n + gamma * (A @ (P * uncovered))
        cand = pos[avail]
        best = cand[np.lexsort((cand, -val[cand]))[0]]
        chosen.append(best)
        avail[best] = False
        uncovered *= 1.0 - A[best]
    return np.asarray(chosen, dtype=int)


def run_xquad(ctx, variant, gamma, norm="minmax"):
    """variant: 'S3_3level' (aspects = global S3 levels, P = catalog share M_p / sum M),
    'binary_tail' (aspects = {tail = L1 ∪ L2}, P = catalog tail share; head items carry no aspect),
    'category_cells' (aspects = comparable (c, p) cells of the categories present among the
    pool's labelled candidates; P(c, p) = m_{c,p} / |C_tau|)."""
    S, G = ctx.S, ctx.G
    lists, rows = [], []
    for t in ctx.split["tune"]:
        sn = _norm(t.score, norm)
        if variant == "S3_3level":
            A, P = G.B[t.rows], G.m
        elif variant == "binary_tail":
            lv = G.level[t.rows]
            A = (lv <= 1).astype(float)[:, None]
            P = np.array([G.m[:2].sum()])
        elif variant == "category_cells":
            A = S.B[t.rows]
            present = np.unique(S.cell_cat[A.sum(axis=0) > 0])
            P = np.zeros(S.n_cells)
            if len(present):
                mask = np.isin(S.cell_cat, present)
                P[mask] = S.m[mask] / len(present)
        else:
            raise ValueError(variant)
        pos = xquad_list(sn, A, P, gamma)
        lists.append(t.ids[pos])
        rows.append(t.rows[pos])
    res = rerank.RunResult(lists, rows, np.full(len(lists), float(len(ctx.split["tune"][0].ids))),
                           np.zeros(len(lists)))
    ev = ctx.evaluate("tune", res, ctx.base["tune"])
    ev["_lists"] = lists
    return ev
