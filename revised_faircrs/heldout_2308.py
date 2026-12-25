"""23.08 held-out confirmation helpers: held-out-only loading with KG evidence, split-generic
xQuAD, and a pairwise paired conversation-cluster bootstrap.

Additive module: no existing revised_faircrs file is modified.

TEST-SPLIT LOCK: all reads go through data.guard, which refuses results_final_test_m2. Only
held-out validation conversations (seed-2200 split) are built; warm and tune events are dropped
right after reading the shared validation files and no ledger is warmed (zero initialisation).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data, groups, rerank
from . import experiment as X
from .bootstrap import conversation_aggregates
from .diagnostics_2306 import _norm, xquad_list


def load_heldout_turns(row_of: dict):
    man = pd.read_csv(data.guard(data.PATHS["val_manifest"]))
    _, _, held = data.split_conversations(man.conv_id)
    man = man[man.conv_id.isin(held)]
    n_events = len(man)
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
        if len(ids) != 500 or len(set(ids)) != 500:
            raise ValueError(f"turn {r.source_record_index}: pool is not 500 distinct items")
        t = data.Turn(int(r.source_record_index), int(r.conv_id), "heldout", ids,
                      np.array([row_of[int(i)] for i in ids]), p.k_gsf_score.to_numpy(float),
                      {"R0": p.q_ei.to_numpy(float), "soft": p.k_gsf_candidate_probability.to_numpy(float)},
                      [int(v) for v in r.targets], [int(e) for e in r.event_ids])
        t.kg_rank = p.kg_rank.to_numpy(int)
        t.kappa = p.kg_confidence.to_numpy(float)
        turns.append(t)
    return turns, n_events


class HeldoutContext(X.Context):
    """Context holding the held-out validation split only; zero-initialised ledgers only."""

    def __init__(self):
        catalog, freq, cats = groups.load_catalog(data.PATHS["catalog"], data.PATHS["profiles"])
        self.catalog, self.freq, self.cats = catalog, freq, cats
        self.S = groups.build_structure(catalog, freq, cats, "S3", X.PRIMARY)
        self.S3 = groups.build_structure(catalog, freq, cats, "S3", X.SECONDARY)
        self.G = groups.build_global_structure(catalog, freq, "S3")
        if (len(self.S.categories), self.S.n_cells, len(self.S3.categories), self.S3.n_cells) != (14, 36, 20, 48):
            raise ValueError("locked S3 structure counts changed")
        self.turns, self.n_events = load_heldout_turns(self.S.row_of)
        self.split = {"heldout": self.turns}
        res = rerank.run_sequence(self.turns, rerank.Baseline(), 0.0)
        self.base = {"heldout": self.evaluate("heldout", res)}
        self.base["heldout"]["_lists"] = res.lists

    def prefix(self, split, init):
        if split != "heldout" or init != "zero":
            raise PermissionError("HeldoutContext: held-out split with a zero-initialised ledger only")
        return []


def run_xquad(ctx, split, variant, gamma, norm="minmax"):
    """Same three xQuAD variants as diagnostics_2306.run_xquad, on any loaded split."""
    S, G = ctx.S, ctx.G
    lists, rows = [], []
    for t in ctx.split[split]:
        sn = _norm(t.score, norm)
        if variant == "S3_3level":
            A, P = G.B[t.rows], G.m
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
    res = rerank.RunResult(lists, rows, np.full(len(lists), 500.0), np.zeros(len(lists)))
    ev = ctx.evaluate(split, res, ctx.base[split])
    ev["_lists"] = lists
    return ev


# ----------------------------------------------------------------------------- pairwise bootstrap
def _cat_terms(E, S):
    """E: [reps x cells] -> D [reps x categories], theta_min [reps x categories], in_C_L_plus mask."""
    reps, nc = E.shape[0], len(S.categories)
    D = np.full((reps, nc), np.nan)
    TH = np.full((reps, nc), np.nan)
    inC = np.zeros((reps, nc), dtype=bool)
    for k in range(nc):
        idx = np.flatnonzero(S.cell_cat == k)
        Ec = E[:, idx].sum(axis=1)
        ok = Ec > 0
        e = np.divide(E[:, idx], Ec[:, None], out=np.zeros((reps, len(idx))), where=ok[:, None])
        D[ok, k] = np.sum((e[ok] - S.m[idx]) ** 2 / S.m[idx], axis=1)
        TH[ok, k] = np.min(e[ok] / S.m[idx], axis=1)
        inC[:, k] = ok
    return D, TH, inC


def _shared_mean(V, mask):
    return np.nanmean(np.where(mask, V, np.nan), axis=1)


class PairedBootstrap:
    """One conversation-resampling draw shared by every system; contrasts X - Y on the categories
    comparable for both (C_L+(X) ∩ C_L+(Y)), per replicate."""

    def __init__(self, turns, lists_by_system: dict, S_list, reps=2000, seed=2308):
        self.S_list = S_list
        self.aggs = {k: conversation_aggregates(turns, v, S_list)[1:] for k, v in lists_by_system.items()}
        n = next(iter(self.aggs.values()))[1].shape[0]
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, n, size=(reps, n))
        counts = np.zeros((reps, n))
        np.add.at(counts, (np.repeat(np.arange(reps), n), draws.ravel()), 1.0)
        self.counts = {"point": np.ones((1, n)), "boot": counts}
        self.reps, self.seed, self.n_conv = reps, seed, n
        self._cache = {}

    def _stats(self, name, mode):
        key = (name, mode)
        if key not in self._cache:
            E, U = self.aggs[name]
            C = self.counts[mode]
            Ur = C @ U
            util = {m: Ur[:, i] / Ur[:, 3] for i, m in enumerate(("Recall@10", "NDCG@10", "MRR@10"))}
            terms = [_cat_terms(C @ E[s], S) for s, S in enumerate(self.S_list)]
            self._cache[key] = (util, terms)
        return self._cache[key]

    def _delta(self, x, y, mode):
        ux, tx = self._stats(x, mode)
        uy, ty = self._stats(y, mode)
        out = {f"d_{m}": ux[m] - uy[m] for m in ("Recall@10", "NDCG@10", "MRR@10")}
        for s, S in enumerate(self.S_list):
            (Dx, THx, Cx), (Dy, THy, Cy) = tx[s], ty[s]
            sh = Cx & Cy
            fx, fy = _shared_mean(Dx, sh), _shared_mean(Dy, sh)
            tag = f"n{S.n_min}"
            out[f"d_F_{tag}"] = fx - fy
            out[f"red_pct_{tag}"] = 100.0 * (fy - fx) / fy
            out[f"d_theta_min_{tag}"] = _shared_mean(THx, sh) - _shared_mean(THy, sh)
            out[f"shared_{tag}"] = sh.sum(axis=1).astype(float)
        return out

    def contrast(self, x, y):
        pt = self._delta(x, y, "point")
        bs = self._delta(x, y, "boot")
        row = {"contrast": f"{x} vs {y}"}
        for k, v in pt.items():
            row[k] = float(v[0])
            if not k.startswith("shared"):
                lo, hi = np.nanpercentile(bs[k], [2.5, 97.5])
                row[f"{k}_lo"], row[f"{k}_hi"] = float(lo), float(hi)
        return row
