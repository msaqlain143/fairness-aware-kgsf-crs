"""23.20 helpers: placebos that take the dialogue entities of another conversation (additive module).

Implements docs/AMENDMENT_4_OTHER_CONVERSATION_PLACEBO.md (Section 18). Folds, grids, selection,
bootstrap, labels and margins come unchanged from ablation_2310 and movielens_2313.
Reads validation files only; everything outside the warm + tune turns is dropped after reading.
"""
from __future__ import annotations

import copy
import json
import subprocess

import numpy as np
import pandas as pd

from . import ablation_2310 as A, data, experiment as X, kbrd_2309 as KB, rankmatched_2317 as R
from .metrics import K, W

AMENDMENT = "docs/AMENDMENT_4_OTHER_CONVERSATION_PLACEBO.md"
ENTITY_BINS = (0, 1, 2, 3, 4, 5)                      # bins 0, 1, 2, 3, 4, 5, 6 or more
MIN_DONORS = 10
KINDS = {"ratio": "Relative shortfall", "fairco": "Cat-FairCo"}
VALUE, RAW, STATIC = "KG-other-dialogue", "KG-other-dialogue-raw", "KG-static"
ARMS = (VALUE, RAW, STATIC)
R_DEP, R_NOT, R_UNRES = "The gain depends on the current dialogue", "The gain is not specific to the dialogue", "Unresolved"
S_DEP, S_NOT = "KG beats the static order", "KG ties with the static order"


def amendment_info() -> dict:
    run = lambda *a: subprocess.run(["git", *a], cwd=X.ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if run("status", "--porcelain", "--", AMENDMENT):
        raise RuntimeError("the amendment differs from its committed version")
    return {"path": AMENDMENT, "commit": run("log", "-1", "--format=%H", "--", AMENDMENT), "sha256": X.sha256(X.ROOT / AMENDMENT)}


# ----------------------------------------------------------------------------- dialogue entities (18.2)
def dialogue_entities(dialogs, e2i) -> list:
    """(movie, entities mentioned before) per recommendation event, as crslab's ReDial and KGSF loaders build them."""
    out = []
    for dialog in dialogs:
        turns, last = [], None
        for u in dialog:
            mv, en = ([e2i[x] for x in u[k] if x in e2i] for k in ("movies", "entity"))
            if u["role"] == last:
                turns[-1][1].extend(en); turns[-1][2].extend(mv)
            else:
                turns.append((u["role"], en, mv))
            last = u["role"]
        seen = set()
        for i, (role, en, mv) in enumerate(turns):
            if i and role == "Recommender":
                out += [(m, frozenset(seen)) for m in mv]
            seen.update(en + mv)
    return out


class Dialogues:
    """Entities, KG ranks of all catalogue movies, conversation and fold of every warm + tune turn."""

    def __init__(self, turns, fold_of, row_of):
        D = data.ROOT / "data/dataset/redial/nltk"
        e2i, valid = (json.loads(data.guard(D / f).read_text(encoding="utf-8")) for f in ("entity2id.json", "valid_data.json"))
        man = pd.read_csv(data.guard(data.PATHS["val_manifest"])).sort_values("event_id")
        ev = dialogue_entities([c["dialog"] for c in valid], e2i)
        kg = pd.read_csv(data.guard(KB.KBRD_PATHS["kg_ranks_R0"]), usecols=["event_id", "context_entity_count", "R0_filtered_retrieved_movie_ids"]).set_index("event_id")
        if [m for m, _ in ev] != man.target_movie_id.tolist() or [len(e) for _, e in ev] != kg.context_entity_count.loc[man.event_id].tolist():
            raise ValueError("rebuilt dialogue entities do not match the saved events")
        ent = dict(zip(man.event_id, (e for _, e in ev)))
        self.sid = np.array([t.sid for t in turns])
        self.conv = np.array([t.conv for t in turns])
        self.fold = np.array([fold_of[t.conv] for t in turns])
        self.ent = [ent[t.event_ids[0]] for t in turns]
        self.bin = np.searchsorted(ENTITY_BINS, [len(e) for e in self.ent])
        self.rank = np.zeros((len(turns), len(row_of)), dtype=np.int16)
        for i, t in enumerate(turns):
            r = [row_of[int(m)] for m in json.loads(kg.R0_filtered_retrieved_movie_ids.loc[t.event_ids[0]])]
            self.rank[i, r] = np.arange(1, len(r) + 1)
        self.at = {int(s): i for i, s in enumerate(self.sid)}

    def donors(self, i) -> np.ndarray:
        """Turns of another conversation in the same fold and entity bin."""
        return np.flatnonzero((self.fold == self.fold[i]) & (self.bin == self.bin[i]) & (self.conv != self.conv[i]))

    def donor(self, i, seed, backbone) -> int:
        d = self.donors(i)
        return int(d[np.random.default_rng([seed, A.BACKBONES.index(backbone), int(self.sid[i]), 3]).integers(len(d))])


def kappa_of(rank) -> np.ndarray:
    return np.where(rank > 0, np.exp(-rank.astype(float) / KB.KG_TAU), 0.0)


def static_orders(dlg: Dialogues, pool) -> np.ndarray:
    """Per turn an array [held-out fold x candidates]: mean kappa over the other conversations of the four tuning folds."""
    convs, ix = np.unique(dlg.conv, return_inverse=True)
    f = np.array([dlg.fold[ix == c][0] for c in range(len(convs))])
    C = np.stack([kappa_of(dlg.rank[ix == c]).mean(axis=0) for c in range(len(convs))])
    pos, out = C > 0, []
    tot, npos, n = (np.stack([v[f != j].sum(axis=0) for j in range(A.N_FOLDS)]) for v in (C, pos, np.ones(len(C))))
    for t in pool:
        c = ix[dlg.at[t.sid]]
        own = (np.arange(A.N_FOLDS) != f[c])[:, None]
        s, k = tot[:, t.rows] - own * C[c, t.rows], npos[:, t.rows] - own * pos[c, t.rows]
        out.append(np.where(k > 0, np.round(s / (n[:, None] - own), 12), 0.0))      # exact zeros stay ties
    return out


# ----------------------------------------------------------------------------- placebos (18.3)
def value_match(t, order, rng) -> np.ndarray:
    """Real kappa values given out in the order of `order`, within level, among comparable-cell candidates."""
    out = t.kappa.copy()
    for p in (0, 1, 2):
        ix = np.flatnonzero(t.comp & (t.lev == p))
        o = np.lexsort((rng.random(len(ix)), -order[ix]))
        out[ix[o]] = np.sort(t.kappa[ix])[::-1]
    return out


def placebo_kappa(arm, t, dlg, static, seed, backbone, heldout=None):
    """(kappa, ordering value) of one turn; `static` is its [held-out fold x candidates] array."""
    rng = lambda k: np.random.default_rng([seed, A.BACKBONES.index(backbone), int(t.sid), k])
    if arm == STATIC:
        return value_match(t, static[heldout], rng(5)), static[heldout]
    d = kappa_of(dlg.rank[dlg.donor(dlg.at[t.sid], seed, backbone), t.rows])
    return (d if arm == RAW else value_match(t, d, rng(4))), d


def tied(t, order) -> np.ndarray:
    """True where another comparable-cell candidate of the same level has the same ordering value."""
    out = np.zeros(len(order), bool)
    for p in (0, 1, 2):
        ix = np.flatnonzero(t.comp & (t.lev == p))
        if len(ix):
            _, inv, n = np.unique(order[ix], return_inverse=True, return_counts=True)
            out[ix] = n[inv] > 1
    return out


STATS = ("n", "n1", "n2", "n3", "changed1", "changed2", "changed3", "zero", "sum", "tied", "positive", "positive_tied", "any_change", "has_entities", "share_entity", "jaccard", "corr", "corr_within")


def turn_stats(t, kappa, order, own=None, donor=None) -> list:
    c = t.comp
    ch, lev, ti = (kappa != t.kappa) & c, t.lev, tied(t, order) & c if order is not None else np.zeros(len(c), bool)
    inter, union = (len(own & donor), len(own | donor)) if donor is not None else (np.nan, np.nan)
    has = np.nan if donor is None else float(union > 0)
    pos = (kappa > 0) & c
    return [c.sum(), *((c & (lev == p)).sum() for p in range(3)), *((ch & (lev == p)).sum() for p in range(3)), (kappa[c] == 0).sum(), kappa[c].sum(), ti.sum(), pos.sum(), (pos & ti).sum(), ch.any(),
            has, float(inter > 0) if has == 1 else np.nan, inter / union if has == 1 else np.nan, *R.rank_correlations(t, kappa)]


# ----------------------------------------------------------------------------- all settings together
def pack(t, S):
    """Cache of a reduced turn for run_grid."""
    t.pat, t.inv = np.unique(S.Abar[t.rows], axis=0, return_inverse=True)
    t.inv = t.inv.ravel()
    t.trow = [S.row_of[int(m)] for m in t.targets]
    return t


def run_grid(turns, kappas, S, S3, kind, grid):
    """One zero-ledger sequence for every (omega, lambda) at once: (V [settings x dims], rows [settings x turns x K]).

    Same rules as rerank.run_sequence with DeficitController(form1, alpha 0) or FairCoController(Vc) inside
    KGModulated, and the same vectors as ablation_2310.fold_vector.
    """
    om, lam = np.array(grid, dtype=float).T
    n, E, E3, U = len(om), np.zeros((len(om), S.n_cells)), np.zeros((len(om), S3.n_cells)), np.zeros((len(om), 4))
    onehot, m = np.eye(len(S.categories))[S.cell_cat], S.m
    R_out = np.zeros((n, len(turns), K), dtype=np.int16)
    uo, oi = np.unique(om, return_inverse=True)
    for i, (t, kap) in enumerate(zip(turns, kappas)):
        Vc = (E @ onehot)[:, S.cell_cat]
        ok = Vc > 0
        if kind == "ratio":
            d = np.where(ok, np.maximum(0.0, 1.0 - np.divide(E, Vc, out=np.zeros_like(E), where=ok) / m), 0.0)
        else:
            d = np.divide(np.maximum(0.0, m * Vc - E), Vc, out=np.zeros_like(E), where=ok)
        b = lam * (t.pat @ d.T)[t.inv]                                              # candidates x settings
        w = (uo + (1.0 - uo) * kap[:, None])[:, oi]
        neg = -(t.score[:, None] + b * w)
        kth = np.partition(neg, K - 1, axis=0)[K - 1]
        sub = np.flatnonzero((neg <= kth).any(axis=1))
        pos = sub[np.argsort(neg[sub], axis=0, kind="stable")[:K]]                  # ties keep the backbone order
        r = t.rows[pos].T
        R_out[:, i] = r
        E += np.einsum("k,skc->sc", W, S.B[r])
        E3 += np.einsum("k,skc->sc", W, S3.B[r])
        for x in t.trow:
            hit = r == x
            h, p = hit.any(axis=1), hit.argmax(axis=1) + 1
            U += np.stack([h, h / np.log2(p + 1), h / p, np.ones(n)], axis=1)
    return np.concatenate([E, E3, U], axis=1), R_out


# ----------------------------------------------------------------------------- grid workers
_G = {}


def init_grid(backbone, S, S3, pool, dlg, static, sets, grid, v0, kg_picks, rs):
    _G.update(b=backbone, S=S, S3=S3, pool=[pack(t, S) for t in pool], dlg=dlg, static=static, sets=sets, grid=grid, v0=v0, kg=kg_picks, rs=rs)


def _choose(V, sub, j, r):
    rest = [k for k in range(A.N_FOLDS) if k != j]
    om, st = zip(*_G["grid"])
    return A.select(V[:, rest].sum(axis=1), _G["v0"][sub][:, rest].sum(axis=1), om, st, _G["S"], _G["S3"], r)


def grid_task(task):
    """(arm, sub, kind, seed, held-out fold or None) -> vectors, picks and displayed rows at the picks and at KG's settings.

    Arm "KG" returns all rows, for the comparison with the saved lists. Rows are returned per evaluation fold.
    """
    arm, sub, kind, seed, held = task
    g, V, L = _G, [], []
    for f in g["sets"][sub]:
        T = [g["pool"][i] for i in f]
        kap = [t.kappa if arm == "KG" else placebo_kappa(arm, t, g["dlg"], g["static"][i], seed, g["b"], held)[0] for i, t in zip(f, T)]
        v, l = run_grid(T, kap, g["S"], g["S3"], kind, g["grid"])
        V.append(v); L.append(l)
    V = np.stack(V, axis=1)
    if arm == "KG":
        return task, V, L
    out = {}
    for j in range(A.N_FOLDS) if held is None else (held,):
        base = np.stack([g["pool"][i].rows[:K] for i in g["sets"][sub][j]])
        for r in g["rs"]:
            i, k = _choose(V, sub, j, r), g["kg"][sub, kind][r][j]
            out[r, j] = (i, base if i is None else L[j][i], base if k is None else L[j][k])
    return task, V, out


def stats_task(seed):
    """[arm x turn x STATS] of one seed; the static order is that of the turn's own evaluation fold."""
    g, d = _G, _G["dlg"]
    out = np.zeros((len(ARMS), len(g["pool"]), len(STATS)))
    for i, t in enumerate(g["pool"]):
        u = d.at[t.sid]
        own, don = d.ent[u], d.ent[d.donor(u, seed, g["b"])]
        for a, arm in enumerate(ARMS):
            k, o = placebo_kappa(arm, t, d, g["static"][i], seed, g["b"], d.fold[u])
            out[a, i] = turn_stats(t, k, o, own, None if arm == STATIC else don)
    return seed, out


def reading(row: dict, display_change: float, margin: float, labels=(R_DEP, R_NOT)) -> str:
    """Section 18.3, same conditions as 17.2; Recall@10 is not used."""
    return {R.R_NOT: labels[0], R.R_RANK: labels[1], R.R_UNRES: R_UNRES}[R.reading(row, display_change, margin)]


def summarise_stats(Z, idx) -> dict:
    """Means over seeds of the turn statistics Z [seeds x turns x STATS] on the turns idx."""
    q = {k: Z[:, idx, i] for i, k in enumerate(STATS)}
    tot = lambda k: q[k].sum(axis=1)
    with np.errstate(all="ignore"):
        m = lambda v: float(np.mean(v))
        mean = lambda k: float(np.nanmean(q[k])) if np.isfinite(q[k]).any() else np.nan
        return {"share_zero_kappa": m(tot("zero") / tot("n")), "mean_kappa": m(tot("sum") / tot("n")), **{f"changed_L{p}": m(tot(f"changed{p}") / tot(f"n{p}")) for p in (1, 2, 3)},
                "changed_all": m(sum(tot(f"changed{p}") for p in (1, 2, 3)) / tot("n")), "turns_changed": mean("any_change"), "share_donors_with_shared_entity": mean("share_entity"), "mean_jaccard": mean("jaccard"),
                "share_candidates_tied": m(tot("tied") / tot("n")), "share_positive_kappa_placed_by_tie_break": m(tot("positive_tied") / tot("positive")),
                "kappa_rank_spearman": mean("corr"), "kappa_rank_within_level_and_bin": mean("corr_within")}


# ----------------------------------------------------------------------------- analysis workers
def init_analysis(st, kg_name, boot_seed, resample_seed, margin):
    _G.clear()
    _G.update(st=st, kg=kg_name, seeds=(boot_seed, resample_seed), margin=margin)


def analysis_task(job):
    """Bootstrap contrasts, display changes and tables of one set of turns and one r."""
    from . import movielens_2313 as M
    sub, r, rows, fb, at_kg = job
    st, turns = _G["st"], _G["st"].turns(sub)
    head = {"backbone": st.b, "turns": sub, "r": r}
    gb = M.Boot(turns, st.as_lists(rows), [st.S, st.S3], st.cfg["reps"], _G["seeds"][0])
    pooled, folds, runs = st.tables(head, turns, rows, fb, gb)
    out = []
    for kind, c in KINDS.items():
        kg = _G["kg"][kind]
        for arm in ARMS:
            name = f"{c} + {arm}"
            ys = [k for k in rows if k.split("#")[0] == name]
            ch = np.mean([A.display_change(turns, list(st.cat[rows[kg]]), list(st.cat[at_kg[y]]), st.S) for y in ys])
            out.append(M.add_labels({**head, "controller": c, "placebo": arm, "contrast": f"{kg} - {name}", "x": kg, "y": name, "fallback_folds_x": fb[kg], "fallback_folds_y": float(np.mean([fb[y] for y in ys])),
                                     **gb.group_contrast(kg, ys, _G["seeds"][1]), "display_change": float(ch)}, _G["margin"]))
    return out, pooled, folds, runs[runs.name.str.contains("#")]


def light(st):
    """Copy of a Study without run results, small enough to send to workers."""
    s = copy.copy(st)
    s.V, s.L, s.selected, s.out = {}, {}, [], {}
    return s
