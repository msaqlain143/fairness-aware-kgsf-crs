"""23.23 helpers: movies already mentioned in the dialogue (additive module).

Implements docs/AMENDMENT_5_REPEATED_MOVIES.md (Section 19). Folds, grids, selection, bootstrap, margins and
the value-matched placebo come unchanged from ablation_2310, movielens_2313 and dialogue_2320.
Reads validation files only; everything outside the warm + tune turns is dropped after reading.
"""
from __future__ import annotations

import copy
import json
import re
import subprocess
import unicodedata

import numpy as np
import pandas as pd

from . import ablation_2310 as A, data, dialogue_2320 as D, experiment as X, kbrd_2309 as KB, movielens_2313 as M
from .metrics import K, W

AMENDMENT = "docs/AMENDMENT_5_REPEATED_MOVIES.md"
POOL = 500
SCORES = {"KGSF": (data.VAL / "kgsf_validation/kgsf_validation_full_scores.npz", "event_ids"),
          "KBRD": (KB.KBRD_DIR / "kbrd_validation_full_scores.npz", "event_id")}
NOKG = {"ratio": M.RS, "fairco": M.CF}
KG = {"ratio": M.RSKG, "fairco": M.CFKG}
PLACEBO = {k: f"{c} + {D.VALUE}" for k, c in D.KINDS.items()}
R_OK, R_NO = "The gain does not depend on repeated movies", "Not shown to survive the removal of repeated movies"


def amendment_info() -> dict:
    run = lambda *a: subprocess.run(["git", *a], cwd=X.ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if run("status", "--porcelain", "--", AMENDMENT):
        raise RuntimeError("the amendment differs from its committed version")
    return {"path": AMENDMENT, "commit": run("log", "-1", "--format=%H", "--", AMENDMENT), "sha256": X.sha256(X.ROOT / AMENDMENT)}


# ----------------------------------------------------------------------------- mentions (19.2)
def norm_title(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


def event_mentions(dialogs, e2i, tag2movie, catalog, twins, titles=None) -> list:
    """(target, movies named before, movies whose title was typed before) per recommendation event.

    Turns are merged exactly as in dialogue_2320.dialogue_entities, so the events have the same order.
    """
    titles = titles or {}
    longest, out = max((len(t.split()) for t in titles), default=0), []
    for dialog in dialogs:
        turns, last = [], None
        for u in dialog:
            if u["role"] != last:
                turns.append((u["role"], [], set(), set()))
            _, mv, named, typed = turns[-1]
            mv.extend(e2i[x] for x in u["movies"] if x in e2i)
            tags = [tag2movie[z] for x in u["text"] for z in re.findall(r"@(\d+)", x)]                      # an unknown tag stops the run
            if not {e2i[x] for x in u["movies"] if x in e2i} <= set(tags):
                raise ValueError("a linked movie has no tag in its message")
            named.update(tags)
            named.update({e2i[x] for x in u["entity"] if x in e2i} & catalog)
            w = norm_title(" ".join(x for x in u["text"] if not x.startswith("@"))).split() if titles else []
            typed.update(m for i in range(len(w)) for n in range(2, longest + 1) if i + n <= len(w) for m in titles.get(" ".join(w[i:i + n]), ()))
            last = u["role"]
        seen, seen_typed = set(), set()
        for i, (role, mv, named, typed) in enumerate(turns):
            if i and role == "Recommender":
                s = frozenset(seen | {y for x in seen for y in twins.get(x, ())})
                out += [(m, s, frozenset(seen_typed - s)) for m in mv]
            seen |= named
            seen_typed |= typed
    return out


def load_mentions(turns, S) -> tuple:
    """(named, typed): bool arrays [turns x catalogue rows] for the given turns."""
    DD = data.ROOT / "data/dataset/redial/nltk"
    e2i, valid = (json.loads(data.guard(DD / f).read_text(encoding="utf-8")) for f in ("entity2id.json", "valid_data.json"))
    lab = pd.read_csv(M.LABEL_FILE, keep_default_na=False)
    tag2movie = {str(a): int(b) for a, b in zip(lab.redial_id, lab.movie)}
    same = lab[lab.imdb_id != ""].groupby("imdb_id").movie.apply(lambda v: set(map(int, v)))
    twins = {m: g - {m} for g in same if len(g) > 1 for m in g}
    titles = {}
    for t, m in zip(lab.redial_title.map(norm_title), lab.movie):
        if len(t.split()) >= 2:
            titles.setdefault(t, []).append(int(m))
    ev = event_mentions([c["dialog"] for c in valid], e2i, tag2movie, set(map(int, lab.movie)), twins, titles)
    man = pd.read_csv(data.guard(data.PATHS["val_manifest"])).sort_values("event_id")
    if [m for m, _, _ in ev] != man.target_movie_id.tolist():
        raise ValueError("rebuilt events do not match the saved events")
    at = dict(zip(man.event_id, ev))
    out = np.zeros((2, len(turns), len(S.catalog)), dtype=bool)
    for i, t in enumerate(turns):
        if len({at[e][1:] for e in t.event_ids}) != 1:
            raise ValueError("events of one turn have different mentions")
        for k in (0, 1):
            out[k, i, [S.row_of[m] for m in at[t.event_ids[0]][k + 1]]] = True
    return out[0], out[1]


# ----------------------------------------------------------------------------- pools after removal (19.4)
def load_scores(backbone, turns, S) -> np.ndarray:
    """Saved full-catalogue scores [turns x catalogue rows]; other events are dropped after reading."""
    path, key = SCORES[backbone]
    with np.load(data.guard(path)) as z:
        at = {int(e): i for i, e in enumerate(z[key])}
        col = np.argsort([S.row_of[int(m)] for m in z["movie_ids"]])
        return z["scores"][[at[t.event_ids[0]] for t in turns]][:, col].astype(float)


def remove_mentioned(t, scores, named, rank, S, size: int = POOL):
    """The turn with the best `size` movies that were not mentioned, and without mentioned targets.

    The frozen pool keeps its own order and scores; movies ranked below it are added in the order of the
    saved full scores (ties by catalogue row).
    """
    inside = np.zeros(len(scores), bool)
    inside[t.rows] = True
    if scores[~inside].size and scores[~inside].max() > scores[t.rows].min() + 1e-5 * max(1.0, abs(scores[t.rows].min())):
        raise ValueError("the frozen pool is not the top of the saved full scores")
    if not np.allclose(scores[t.rows], t.score, rtol=1e-5, atol=1e-5):
        raise ValueError("saved full scores differ from the frozen pool")
    keep = ~named[t.rows]
    extra = np.flatnonzero(~inside & ~named)
    extra = extra[np.argsort(-scores[extra], kind="stable")][:size - keep.sum()]
    r = copy.copy(t)
    r.rows = np.concatenate([t.rows[keep], extra])
    r.ids = np.asarray(S.catalog)[r.rows]
    r.score = np.concatenate([t.score[keep], np.minimum(scores[extra], t.score[-1])])                 # rounding must not lift a refilled movie
    r.kg_rank = np.concatenate([t.kg_rank[keep], rank[extra]])
    r.kappa = np.concatenate([t.kappa[keep], D.kappa_of(rank[extra])])
    r.q = {"R0": np.ones(len(r.rows))}                                                          # tau_q = 0: every candidate eligible
    r.targets = [m for m in t.targets if not named[S.row_of[int(m)]]]
    r.listed = [m for m in t.listed if not named[S.row_of[int(m)]]]
    return r


# ----------------------------------------------------------------------------- description (19.3)
def describe_lists(rows, named, comparable) -> dict:
    """Shares of displayed slots and discounted exposure with already mentioned movies; rows [turns x K]."""
    m, c = np.take_along_axis(named, rows.astype(int), axis=1), comparable[rows]
    return {"top10_slots_mentioned": m.mean(), "turns_with_a_mentioned_movie": m.any(axis=1).mean(), "exposure_mentioned": (m @ W).sum() / (W.sum() * len(m)),
            "comparable_exposure_mentioned": ((m & c) @ W).sum() / (c @ W).sum()}


def describe_kappa(turns, kappas, named) -> dict:
    n = nm = s = sm = 0.0
    for t, k, nam in zip(turns, kappas, named):
        p = t.comp & (k > 0)
        q = nam[t.rows] & p
        n, nm, s, sm = n + p.sum(), nm + q.sum(), s + k[p].sum(), sm + k[q].sum()
    return {"positive_kappa_candidates_mentioned": nm / n, "kappa_sum_mentioned": sm / s}


def describe_hits(turns, rows, named, row_of) -> dict:
    h = [(row_of[int(m)] in set(r.tolist()), nam[row_of[int(m)]]) for t, r, nam in zip(turns, rows, named) for m in t.targets]
    hit, men = np.array(h, dtype=bool).T
    return {"targets": len(h), "targets_mentioned": men.mean(), "hits": int(hit.sum()), "hits_mentioned": (hit & men).sum() / max(hit.sum(), 1)}


# ----------------------------------------------------------------------------- workers
_G = {}


def init_arms(S, S3, pool, sets, cfg):
    _G.update(S=S, S3=S3, pool=[D.pack(t, S) for t in pool], sets=sets, cfg=cfg)


def arm_task(task):
    """All settings of the backbone, a no-KG or a KG arm on every fold: (task, V, [rows per fold])."""
    sub, system = task
    kind, V, L = "ratio" if system in (M.BB, M.RS, M.RSKG) else "fairco", [], []
    for f in _G["sets"][sub]:
        T = [_G["pool"][i] for i in f]
        v, l = D.run_grid(T, [t.kappa for t in T], _G["S"], _G["S3"], kind, M.grid(system, _G["cfg"]))
        V.append(v); L.append(l)
    return task, np.stack(V, axis=1), L


def rebuild_task(task):
    """Lists of one placebo seed at its saved settings: (task, summed vector, rows over the folds)."""
    sub, kind, seed, picks = task
    g, V, L = D._G, 0.0, []
    for f, pick in zip(g["sets"][sub], picks):
        T = [g["pool"][i] for i in f]
        kap = [D.placebo_kappa(D.VALUE, t, g["dlg"], None, seed, g["b"])[0] for t in T]
        v, l = D.run_grid(T, kap, g["S"], g["S3"], kind, [pick])
        V = V + v[0]; L.append(l[0])
    return task, V, np.concatenate(L)


# ----------------------------------------------------------------------------- reading (19.4)
def contrast_ok(q, margin) -> bool:
    return bool(q["d_F_n5"] <= -margin and q["d_F_n5_hi"] < 0 and q["p_holm"] < 0.05)


def reading(nokg, placebo, margin) -> str:
    return R_OK if contrast_ok(nokg, margin) and contrast_ok(placebo, margin) else R_NO
