"""23.10 helpers: cross-fitted KG ablation with kappa placebos (additive module).

Implements docs/PROTOCOL_23_10_to_23_12.md, Sections 3-12. Uses the existing controllers
(rerank, diagnostics.KGModulated) and PairedBootstrap unchanged. Only warm and tune validation
turns are loaded; the loaders refuse or drop every other split.
"""
from __future__ import annotations

import copy
import math
import warnings

import numpy as np

from . import data, diagnostics as Dg, diagnostics_2306 as D6, groups, heldout_2308 as H, kbrd_2309 as KB, rerank
from .metrics import K, W, pair_utility

BACKBONES = ("KGSF", "KBRD")
LAMS = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0, 256.0, 384.0, 512.0)
LAMS_DENSE = tuple(float(v) for v in np.geomspace(0.5, 512.0, 76))
OMEGAS = (0.0, 0.25, 0.5, 0.75)
N_FOLDS, FOLD_SEED = 5, 2310
FLAT_STD = 0.1
F_MARGIN, RECALL_MARGIN = 0.15, 0.003
EPS = 1e-12


# ----------------------------------------------------------------------------- data (Sections 2-4)
def load_structures():
    """Locked S3 structures for n_min = 5 (primary) and 3 (secondary)."""
    catalog, freq, cats = groups.load_catalog(data.PATHS["catalog"], data.PATHS["profiles"])
    S, S3 = (groups.build_structure(catalog, freq, cats, "S3", n) for n in (5, 3))
    if (len(S.categories), S.n_cells, len(S3.categories), S3.n_cells) != (14, 36, 20, 48):
        raise ValueError("locked S3 structure counts changed")
    return S, S3


def load_turns(backbone: str, S) -> list:
    """Warm + tune turns in sigma order, with near-flat and no-KG flags from the full Top-500."""
    turns = D6.load_turns(S.row_of) if backbone == "KGSF" else KB.load_kbrd_turns(S.row_of, ("warm", "tune"))[0]
    if {t.split for t in turns} != {"warm", "tune"}:
        raise PermissionError("23.10 lock: warm and tune validation turns only")
    turns = sorted(turns, key=lambda t: t.sid)
    for t in turns:
        t.flat = bool(np.std(t.score) < FLAT_STD)
        t.no_kg = bool((t.kg_rank == 0).all())
    return turns


def assign_folds(conv_ids, seed: int = FOLD_SEED, n: int = N_FOLDS) -> dict:
    """Protocol Section 4: sorted ids, seeded shuffle, array_split."""
    conv = np.array(sorted(set(map(int, conv_ids))))
    np.random.default_rng(seed).shuffle(conv)
    return {int(c): j for j, part in enumerate(np.array_split(conv, n)) for c in part}


def comparable(S, rows) -> np.ndarray:
    """True for candidates in at least one comparable cell (only these can get a correction)."""
    return S.B[rows].sum(axis=1) > 0


def reduce_pool(t, S, k: int = K):
    """Same turn with all comparable-cell candidates and the k best-ranked other candidates.

    The others all have correction 0 and keep their backbone order, so at most the first k of them
    can be displayed. The displayed list is therefore identical to that of the full pool.
    """
    c = comparable(S, t.rows)
    keep = np.sort(np.concatenate([np.flatnonzero(c), np.flatnonzero(~c)[:k]]))
    r = copy.copy(t)
    r.ids, r.rows, r.score, r.kappa, r.kg_rank = (a[keep] for a in (t.ids, t.rows, t.score, t.kappa, t.kg_rank))
    r.q = {key: v[keep] for key, v in t.q.items()}
    r.comp, r.lev = c[keep], S.level[r.rows]
    return r


# ----------------------------------------------------------------------------- placebos (Section 7)
def shuffled_kappa(t, seed: int, backbone: str, across_levels: bool = False) -> np.ndarray:
    """kappa permuted among comparable-cell candidates of the turn, within level or across levels."""
    key = [seed, BACKBONES.index(backbone), int(t.sid)] + ([1] if across_levels else [])
    rng = np.random.default_rng(key)
    out = t.kappa.copy()
    for idx in ([np.flatnonzero(t.comp)] if across_levels else
                [np.flatnonzero(t.comp & (t.lev == p)) for p in (0, 1, 2)]):
        out[idx] = t.kappa[idx][rng.permutation(len(idx))]
    return out


def with_kappa(turns, seed, backbone, across_levels):
    out = []
    for t in turns:
        c = copy.copy(t)
        c.kappa = shuffled_kappa(t, seed, backbone, across_levels)
        out.append(c)
    return out


# ----------------------------------------------------------------------------- running settings
def controller(S, kind: str, omega: float, lam: float):
    """kind 'ratio' (Form 1, alpha = 0) or 'fairco' (Vc). omega = 1 is the controller without KG."""
    base = rerank.DeficitController(S, "form1", 0.0, lam) if kind == "ratio" else rerank.FairCoController(S, lam, "Vc")
    return base if omega == 1.0 else Dg.KGModulated(base, omega)


def run_lists(turns, S, kind, omega, lam):
    """One sequence with a zero ledger. lam = 0 is the backbone."""
    return rerank.run_sequence(turns, controller(S, kind, omega, lam) if lam else rerank.Baseline(), 0.0)


def fold_vector(turns, res, S, S3) -> np.ndarray:
    """[E on S cells | E on S3 cells | hits, ndcg, rr, pairs] of one sequence."""
    e, e3, u = np.zeros(S.n_cells), np.zeros(S3.n_cells), np.zeros(4)
    for t, lst, rows in zip(turns, res.lists, res.rows):
        w = W[: len(rows)]
        e += w @ S.B[rows]
        e3 += w @ S3.B[rows]
        for tgt in t.targets:
            u += (*pair_utility(lst, tgt), 1.0)
    return np.concatenate([e, e3, u])


def summarize(V: np.ndarray, S, S3) -> dict:
    """Metrics from pooled vectors V [settings x dims]: own F, coverage, theta_min, utility."""
    V = np.atleast_2d(V)
    out = {}
    for tag, st, lo in (("n5", S, 0), ("n3", S3, S.n_cells)):
        D, TH, inC = H._cat_terms(V[:, lo:lo + st.n_cells], st)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[f"F_{tag}"] = np.nanmean(D, axis=1)
            out[f"mean_theta_min_{tag}"] = np.nanmean(TH, axis=1)
            out[f"worst_theta_min_{tag}"] = np.nanmin(TH, axis=1)
        out[f"covered_{tag}"] = inC.sum(axis=1)
    u = V[:, -4:]
    for i, m in enumerate(("Recall@10", "NDCG@10", "MRR@10")):
        out[m] = u[:, i] / u[:, 3]
    return out


# ----------------------------------------------------------------------------- selection (Section 6)
def _order(m, idx, omegas, lams, primary):
    return min(idx, key=lambda i: (*(p[i] for p in primary), lams[i], -omegas[i]))


def select(V_sel, v0_sel, omegas, lams, S, S3, r: float):
    """Lowest own F with coverage >= backbone and Recall and NDCG retention >= r. None = backbone."""
    m, b = summarize(V_sel, S, S3), summarize(v0_sel, S, S3)
    ok = feasible_mask(m, b, r)
    idx = np.flatnonzero(ok)
    return None if not len(idx) else _order(m, idx, omegas, lams, (m["F_n5"], -m["Recall@10"]))


def feasible_mask(m, b, r):
    return ((m["covered_n5"] >= b["covered_n5"][0]) & (m["Recall@10"] >= r * b["Recall@10"][0] - EPS)
            & (m["NDCG@10"] >= r * b["NDCG@10"][0] - EPS))


def select_neighbourhood(V_sel, v0_sel, omegas, lams, S, S3, r: float, slack: float = 0.01):
    """23.07 rule at one r: interior lambda, all grid neighbours feasible at r - slack, lowest worst F."""
    m, b = summarize(V_sel, S, S3), summarize(v0_sel, S, S3)
    ok, oks = feasible_mask(m, b, r), feasible_mask(m, b, r - slack)
    lg, og = sorted(set(lams)), sorted(set(omegas))
    at = {(o, l): i for i, (o, l) in enumerate(zip(omegas, lams))}
    best = None
    for (o, l), i in at.items():
        li, oi = lg.index(l), og.index(o)
        if not ok[i] or li in (0, len(lg) - 1):
            continue
        nb = [at[o, lg[li - 1]], at[o, lg[li + 1]]] + [at[og[j], l] for j in (oi - 1, oi + 1) if 0 <= j < len(og)]
        if not oks[nb].all():
            continue
        c = (max(m["F_n5"][[i, *nb]]), -m["NDCG@10"][i], l, -o, i)
        best = c if best is None or c < best else best
    return None if best is None else best[-1]


def select_reverse(V_sel, v0_sel, omegas, lams, S, S3, share: float):
    """Highest Recall@10 with coverage >= backbone and F <= share x backbone F (Section 8)."""
    m, b = summarize(V_sel, S, S3), summarize(v0_sel, S, S3)
    idx = np.flatnonzero((m["covered_n5"] >= b["covered_n5"][0]) & (m["F_n5"] <= share * b["F_n5"][0] + EPS))
    return None if not len(idx) else _order(m, idx, omegas, lams, (-m["Recall@10"], m["F_n5"]))


# ----------------------------------------------------------------------------- inference (Section 9)
def bootstrap_p(d) -> float:
    """Two-sided bootstrap tail probability matching the percentile interval."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    return float(min(1.0, 2 * min(1 + (d >= 0).sum(), 1 + (d <= 0).sum()) / (len(d) + 1)))


def holm(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    o = np.argsort(p, kind="stable")
    out = np.empty(len(p))
    out[o] = np.minimum(1.0, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return out


class GroupBootstrap(H.PairedBootstrap):
    """PairedBootstrap plus contrasts X - mean over a list of comparators (Section 7).

    F uses, per replicate, the categories exposed by X and by every comparator.
    """

    def _parts(self, x, ys, mode, s):
        tx = self._stats(x, mode)[1][s]
        ty = [self._stats(y, mode)[1][s] for y in ys]
        sh = np.logical_and.reduce([tx[2]] + [t[2] for t in ty])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return sh, H._shared_mean(tx[0], sh), np.stack([H._shared_mean(t[0], sh) for t in ty])

    def group_contrast(self, x, ys, resample_seed=None):
        ys = [ys] if isinstance(ys, str) else list(ys)
        row, boot = {"n_comparators": len(ys)}, {}
        for s, S in enumerate(self.S_list):
            tag = f"n{S.n_min}"
            sh, fx, fy = self._parts(x, ys, "point", s)
            shb, bx, by = self._parts(x, ys, "boot", s)
            row.update({f"F_x_{tag}": fx[0], f"F_y_{tag}": fy[:, 0].mean(), f"shared_{tag}": int(sh.sum()),
                        f"shared_boot_min_{tag}": int(shb.sum(axis=1).min()),
                        f"invalid_reps_{tag}": int((shb.sum(axis=1) == 0).sum())})
            row[f"d_F_{tag}"], boot[f"d_F_{tag}"] = fx[0] - fy[:, 0].mean(), bx - by.mean(axis=0)
            if resample_seed is not None and len(ys) > 1 and s == 0:
                pick = np.random.default_rng(resample_seed).integers(0, len(ys), size=(len(ys), by.shape[1]))
                d = bx - np.take_along_axis(by, pick, axis=0).mean(axis=0)
                row["d_F_n5_seedresampled_lo"], row["d_F_n5_seedresampled_hi"] = np.nanpercentile(d, [2.5, 97.5])
        for m in ("Recall@10", "NDCG@10", "MRR@10"):
            for mode in ("point", "boot"):
                d = self._stats(x, mode)[0][m] - np.mean([self._stats(y, mode)[0][m] for y in ys], axis=0)
                if mode == "point":
                    row[f"d_{m}"] = d[0]
                else:
                    boot[f"d_{m}"] = d
        for key, d in boot.items():
            row[f"{key}_lo"], row[f"{key}_hi"] = np.nanpercentile(d, [2.5, 97.5])
        row["d_F_n5_boot_mean"], row["d_F_n5_boot_se"] = np.nanmean(boot["d_F_n5"]), np.nanstd(boot["d_F_n5"], ddof=1)
        row["point_outside_interval"] = bool(not row["d_F_n5_lo"] <= row["d_F_n5"] <= row["d_F_n5_hi"])
        row["p_raw"] = bootstrap_p(boot["d_F_n5"])
        return row


def decide(nokg: dict, shuf: dict) -> tuple[str, dict]:
    """Protocol Section 11 for one backbone; each row needs p_holm. Returns (label, checks)."""
    rows = (nokg, shuf)
    chk = {
        "1_not_testable": bool(nokg["F_y_n5"] < F_MARGIN or shuf["F_y_n5"] < F_MARGIN),
        "2_supported": bool(all(r["p_holm"] < 0.05 and r["d_F_n5_hi"] < 0 and -r["d_F_n5"] >= F_MARGIN
                                and r["d_Recall@10_lo"] > -RECALL_MARGIN for r in rows)),
        "3_no_meaningful_benefit": bool(all(-F_MARGIN < r["d_F_n5_lo"] and r["d_F_n5_hi"] < F_MARGIN for r in rows)),
    }
    for key, label in (("1_not_testable", "Not testable at this margin"), ("2_supported", "Supported"),
                       ("3_no_meaningful_benefit", "No meaningful benefit")):
        if chk[key]:
            return label, chk
    return "Unresolved", chk


# ----------------------------------------------------------------------------- descriptive (Section 8)
def interpolate_curve(ret, F, ok, grid):
    """F at given retention, linear between the Pareto-optimal feasible points of one method."""
    pts = sorted((x, f) for x, f, o in zip(ret, F, ok) if o)
    par, best = [], math.inf
    for x, f in reversed(pts):          # from high to low retention, keep strict F improvements
        if f < best:
            best = f
            if par and par[-1][0] == x:
                par[-1] = (x, f)
            else:
                par.append((x, f))
    if not par:
        return np.full(len(grid), np.nan)
    xs, fs = np.array(par[::-1]).T
    return np.interp(grid, xs, fs, left=np.nan, right=np.nan)


def display_change(turns, lists_a, lists_b, S) -> float:
    """1 - |shared| / |either| over displayed comparable-cell movies, pooled over turns (Section 7)."""
    inter = union = 0
    for a, b in zip(lists_a, lists_b):
        A, B = ({int(i) for i in l if S.B[S.row_of[int(i)]].any()} for l in (a, b))
        inter, union = inter + len(A & B), union + len(A | B)
    return 1 - inter / union if union else float("nan")
