"""Turn-level post-ranking under C1-C3.

C1  each displayed list is K distinct items from the turn's frozen Top-500 pool I_tau.
C2  eligibility-first: the eligible items I_tau^+ = {i : q_tau(i) >= tau_q} fill the list first,
    ordered by adjusted score (ties broken by original KGSF rank). If |I_tau^+| < K, the
    remaining slots are filled with ineligible items in original KGSF order.
C3  non-anticipative: the list for turn tau depends only on turns before tau (the ledger)
    and on tau's own pool. Exactly one list is served, and the ledger updated once, per turn.

Controllers compute a per-candidate bonus b_tau(i) from a pre-display ledger
V^pre_{c,p} = exposure already given to G_{c,p}. Adjusted score = yhat_tau(i) + b_tau(i)
for eligible candidates.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .metrics import K, W


# ----------------------------------------------------------------------------- C1 + C2
def select_list(scores: np.ndarray, eligible: np.ndarray, bonus: np.ndarray | None = None, k: int = K):
    """Return (positions of the K displayed items in the pool, number of fallback slots).

    Positions index the pool, which is sorted by original KGSF rank (position 0 = rank 1).
    """
    n = len(scores)
    pos = np.arange(n)
    elig = np.flatnonzero(eligible)
    adj = scores[elig] + (bonus[elig] if bonus is not None else 0.0)
    order = elig[np.lexsort((pos[elig], -adj))]
    chosen = list(order[:k])
    fallback = 0
    if len(chosen) < k:
        for p in pos:  # original KGSF order
            if not eligible[p]:
                chosen.append(p)
                fallback += 1
                if len(chosen) == k:
                    break
    return np.asarray(chosen[:k], dtype=int), fallback


# ----------------------------------------------------------------------------- deficits
def deficit(V: np.ndarray, S, form: str, alpha: float) -> np.ndarray:
    """Pre-display deficit per cell.

    Form 1 (bounded ratio): d = max(0, 1 - theta_hat)
    Form 2 (normalised chi^2 marginal descent): d = max(0, 1 - theta_hat / (D_hat_c + 1)).
    dD_c/dV_{c,p} = (2/V_c)(theta_p - (D_c + 1)), so exposure to p lowers D_c iff
    theta_p < D_c + 1. Form 2 is that descent margin divided by (D_c + 1), so d lies in [0, 1].
    theta_hat uses e_hat = (V + alpha m) / (V_c + alpha). With alpha = 0, d = 0 wherever V_c = 0.
    """
    Vc = S.category_sum(V)
    m = S.m
    if alpha == 0:
        ehat = np.divide(V, Vc, out=np.zeros_like(V), where=Vc > 0)
    else:
        ehat = (V + alpha * m) / (Vc + alpha)
    theta = ehat / m
    if form == "form1":
        d = np.maximum(0.0, 1.0 - theta)
    elif form == "form2":
        Dhat = S.category_sum((ehat - m) ** 2 / m)
        d = np.maximum(0.0, 1.0 - theta / (Dhat + 1.0))
    else:
        raise ValueError(form)
    if alpha == 0:
        d = np.where(Vc > 0, d, 0.0)
    return d


# ----------------------------------------------------------------------------- controllers
class Baseline:
    """A0 / N1: no bonus (with tau_q = 0 this is exactly the frozen KGSF Top-10)."""
    name = "none"

    def bonus(self, turn):
        return None

    def update(self, rows):
        pass


class DeficitController:
    """Revised A3: lambda * mean over the item's comparable cells of the pre-display deficit."""

    def __init__(self, S, form="form1", alpha=1.0, lam=1.0, history=True):
        self.S, self.form, self.alpha, self.lam, self.history = S, form, alpha, lam, history
        self.V = np.zeros(S.n_cells)

    def bonus(self, turn):
        if not self.history:
            self.V[:] = 0.0  # N4: fresh ledger every turn
        d = deficit(self.V, self.S, self.form, self.alpha)
        return self.lam * (self.S.Abar[turn.rows] @ d)

    def update(self, rows):
        self.V += W[: len(rows)] @ self.S.B[rows]


class FairCoController:
    """B1 FairCo-style amortised proportional controller (Morik et al., SIGIR 2020).

    err(c, p) = max(0, m_{c,p} V_c - V_{c,p}), i.e. the cumulative exposure shortfall against
    the merit-proportional target. norm="turns" divides by the number of turns already served
    (the per-turn amortised error); norm="Vc" divides by V_c (the share shortfall, in [0, 1]).
    Bonus = lambda * mean of err over the item's comparable cells.
    """

    def __init__(self, S, lam=1.0, norm="turns"):
        self.S, self.lam, self.norm = S, lam, norm
        self.V = np.zeros(S.n_cells)
        self.t = 0

    def bonus(self, turn):
        Vc = self.S.category_sum(self.V)
        err = np.maximum(0.0, self.S.m * Vc - self.V)
        if self.norm == "turns":
            err = err / max(self.t, 1)
        else:
            err = np.divide(err, Vc, out=np.zeros_like(err), where=Vc > 0)
        return self.lam * (self.S.Abar[turn.rows] @ err)

    def update(self, rows):
        self.V += W[: len(rows)] @ self.S.B[rows]
        self.t += 1


# ----------------------------------------------------------------------------- B2 calibration
def _kl_cat(v, m, a):
    s = v.sum()
    if s <= 0:
        return 0.0
    e = (1 - a) * (v / s) + a * m
    return float(np.sum(e * np.log(e / m)))


def calibrated_list(turn, S, gamma: float, eligible: np.ndarray, k: int = K, a: float = 0.01):
    """B2 per-list calibrated reranker (Steck, RecSys 2018), greedy slot by slot under C2.

    Slot j adds the remaining eligible candidate that maximises
    (1 - gamma) * norm(yhat_i) - gamma * sum_{c in C(i) ∩ C+} [KL(e~_c(L ∪ i) || m_c) - KL(e~_c(L) || m_c)],
    where e~ is the position-weighted list exposure share over P_c, smoothed as (1 - a) e + a m
    (a = 0.01, as in Steck), and categories absent from the list contribute 0.
    Maximising the per-slot change is equivalent to maximising the full-list objective.
    Ineligible fallback follows C2.
    """
    sc = turn.score
    ns = (sc - sc.min()) / (sc.max() - sc.min()) if sc.max() > sc.min() else np.zeros_like(sc)
    elig = [p for p in range(len(sc)) if eligible[p]]
    cells_of = {p: np.flatnonzero(S.B[turn.rows[p]]) for p in elig}
    labelled = [p for p in elig if len(cells_of[p])]
    unlabelled = [p for p in elig if not len(cells_of[p])]  # already in KGSF order
    cur = np.zeros(S.n_cells)
    chosen, used = [], set()
    ui = 0
    for j in range(k):
        best, best_val = None, -math.inf
        while ui < len(unlabelled) and unlabelled[ui] in used:
            ui += 1
        if ui < len(unlabelled):
            best, best_val = unlabelled[ui], (1 - gamma) * ns[unlabelled[ui]]
        for p in labelled:
            if p in used:
                continue
            delta = 0.0
            for ci in np.unique(S.cell_cat[cells_of[p]]):
                idx = np.flatnonzero(S.cell_cat == ci)
                new = cur[idx].copy()
                hit = np.isin(idx, cells_of[p])
                new[hit] += W[j]
                delta += _kl_cat(new, S.m[idx], a) - _kl_cat(cur[idx], S.m[idx], a)
            val = (1 - gamma) * ns[p] - gamma * delta
            if val > best_val + 1e-15 or (abs(val - best_val) <= 1e-15 and best is not None and p < best):
                best, best_val = p, val
        if best is None:
            break
        chosen.append(best)
        used.add(best)
        cur[cells_of.get(best, np.array([], dtype=int))] += W[j]
    fallback = 0
    if len(chosen) < k:
        for p in range(len(sc)):
            if not eligible[p]:
                chosen.append(p)
                fallback += 1
                if len(chosen) == k:
                    break
    return np.asarray(chosen, dtype=int), fallback


# ----------------------------------------------------------------------------- sequence runner
@dataclass
class RunResult:
    lists: list          # displayed movie ids per evaluated turn
    rows: list           # catalog rows per evaluated turn
    n_eligible: np.ndarray
    fallback: np.ndarray


def run_sequence(turns, controller, tau_q: float, qkey: str = "R0", prefix=(), calibrate=None):
    """Serve one list per turn in the given order (C3). Prefix turns warm the ledger only.

    calibrate: (S, gamma) to use the B2 per-list reranker instead of a ledger controller.
    """
    lists, rows_out, nel, fb = [], [], [], []
    for phase, seq in (("prefix", prefix), ("eval", turns)):
        for t in seq:
            eligible = t.q[qkey] >= tau_q
            if calibrate is not None:
                pos, f = calibrated_list(t, calibrate[0], calibrate[1], eligible)
            else:
                pos, f = select_list(t.score, eligible, controller.bonus(t))
            r = t.rows[pos]
            controller.update(r) if controller is not None else None
            if phase == "eval":
                lists.append(t.ids[pos])
                rows_out.append(r)
                nel.append(int(eligible.sum()))
                fb.append(f)
    return RunResult(lists, rows_out, np.asarray(nel), np.asarray(fb))
