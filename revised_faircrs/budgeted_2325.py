"""23.25 helpers: calibrated relevance, gradient correction and accuracy budget (additive module).

Implements docs/AMENDMENT_6_BUDGETED_CORRECTION.md (Section 20). Pools without mentioned movies come from
repeated_2323; folds, selection, bootstrap and margins come unchanged from ablation_2310 and movielens_2313.
"""
from __future__ import annotations

import subprocess

import numpy as np

from . import ablation_2310 as A, experiment as X, movielens_2313 as M, rerank
from .metrics import K, W

AMENDMENT = "docs/AMENDMENT_6_BUDGETED_CORRECTION.md"
GB, GP, CR, GBK, RK = "Gradient + budget", "Gradient, fixed price", "Cat-FairCo on calibrated relevance", "Gradient + budget + KG", "Calibrated relevance + KG"
NEW = (GB, GP, CR, GBK, RK)
WITH_KG = (GBK, RK)
V0, ETA, LAM1, BACKOFF = 1.0, 0.1, 1e-3, 12
EPS = tuple(float(v) for v in np.geomspace(0.002, 0.6, 26))
PRICES = tuple(float(v) for v in np.geomspace(1e-4, 10.0, 26))
BETTER, LOWER, WORSE, NOT = "Better", "Lower F, accuracy not settled", "Worse", "Not shown to be better"


def amendment_info() -> dict:
    run = lambda *a: subprocess.run(["git", *a], cwd=X.ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if run("status", "--porcelain", "--", AMENDMENT):
        raise RuntimeError("the amendment differs from its committed version")
    return {"path": AMENDMENT, "commit": run("log", "-1", "--format=%H", "--", AMENDMENT), "sha256": X.sha256(X.ROOT / AMENDMENT)}


def grid(system: str, smoke: bool = False) -> tuple:
    if system == RK:
        return (0.0,)
    g = EPS if system in (GB, GBK) else PRICES
    return (g[3], g[13], g[22]) if smoke else g


# ----------------------------------------------------------------------------- calibrated relevance (20.3)
def kappa_log(rank) -> np.ndarray:
    r = np.asarray(rank, dtype=float)
    return np.where(r > 0, 1.0 / np.log2(1.0 + np.maximum(r, 1.0)), 0.0)


def features(t) -> np.ndarray:
    """[candidates x 3]: score, kappa, -log rank; candidates are in backbone order."""
    return np.stack([np.asarray(t.score, float), kappa_log(t.kg_rank), -np.log(np.arange(1, len(t.rows) + 1))], axis=1)


def fit_data(turns, row_of) -> tuple:
    """(features, positions, index of the turn) of every target that is in its pool."""
    F, at = [features(t) for t in turns], []
    if len({len(f) for f in F}) != 1:
        raise ValueError("pools of different size")
    for i, t in enumerate(turns):
        for m in t.targets:
            p = np.flatnonzero(t.rows == row_of[int(m)])
            at += [(i, int(p[0]))] if len(p) else []
    return np.stack(F), np.array(at, dtype=int).reshape(-1, 2)


def _loglik(F, at, th):
    z = F @ th
    z -= z.max(axis=1, keepdims=True)
    s = np.log(np.exp(z).sum(axis=1))
    return float((z[at[:, 0], at[:, 1]] - s[at[:, 0]]).sum()), np.exp(z - s[:, None])


def fit(F, at, use_kg: bool, steps: int = 200) -> np.ndarray:
    """Conditional logit with coefficients >= 0 (projected Newton); stops the run if it does not converge."""
    if not len(at):
        raise ValueError("no target in the pools")
    used, where = np.unique(at[:, 0], return_inverse=True)                        # turns without a target add nothing
    F, at = F[used], np.stack([where.ravel(), at[:, 1]], axis=1)
    scale = np.maximum(F.reshape(-1, 3).std(axis=0), 1e-12)                       # conditioning only
    F, n = F / scale, np.bincount(at[:, 0], minlength=len(F)).astype(float)
    th, allow = np.array([0.5, 0.0, 0.5]), np.array([True, bool(use_kg), True])
    ll, q = _loglik(F, at, th)
    for _ in range(steps):
        mu = np.einsum("ij,ijk->ik", q, F)
        g = F[at[:, 0], at[:, 1]].sum(axis=0) - n @ mu
        free = allow & ~((th <= 0) & (g <= 0))
        if not free.any() or np.abs(g[free]).max() < 1e-6 * len(at):
            return th / scale
        H = np.einsum("i,ij,ijk,ijl->kl", n, q, F, F, optimize=True) - np.einsum("i,ik,il->kl", n, mu, mu)
        d = np.zeros(3)
        d[free] = np.linalg.solve(H[np.ix_(free, free)] + 1e-9 * len(at) * np.eye(free.sum()), g[free])
        a = 1.0
        while a > 1e-10:
            new = np.where(allow, np.maximum(th + a * d, 0.0), 0.0)
            l2, q2 = _loglik(F, at, new)
            if l2 >= ll - 1e-10 * abs(ll) and not np.array_equal(new, th):
                break
            a /= 2
        else:
            break
        th, ll, q = new, l2, q2
    raise RuntimeError("the relevance fit did not converge")


def rho_of(f: np.ndarray, coef) -> np.ndarray:
    z = f @ np.asarray(coef, float)
    z = np.exp(z - z.max())
    return z / z.sum()


# ----------------------------------------------------------------------------- correction
def correction(V, S, tau: int) -> np.ndarray:
    """g per cell: minus tau times the derivative of F at ledger V (> 0 in every category)."""
    Vc = S.category_sum(V)
    th = V / Vc / S.m
    D = S.category_sum(S.m * (th - 1.0) ** 2)
    return 2.0 * tau / (len(S.categories) * Vc) * (1.0 + D - th)


def shortfall(V, S) -> np.ndarray:
    """Cat-FairCo error with norm "Vc", as in rerank.FairCoController."""
    Vc = S.category_sum(V)
    return np.divide(np.maximum(0.0, S.m * Vc - V), Vc, out=np.zeros_like(V), where=Vc > 0)


class Reference:
    """Algorithm 1 written step by step, without caches; used only to check `sequence`."""

    def __init__(self, S, eps):
        self.S, self.eps, self.V, self.lam, self.tau, self.allowed, self.spent = S, eps, V0 * S.m, LAM1, 0, 0.0, 0.0

    def step(self, rows, p):
        self.tau += 1
        g, item = correction(self.V, self.S, self.tau), np.zeros(len(rows))
        for i, r in enumerate(rows):
            for cell in np.flatnonzero(self.S.B[r]):
                item[i] += g[cell]
        u = lambda l: sum(W[k] * p[i] for k, i in enumerate(l))
        top = u(sorted(range(len(p)), key=lambda i: (-p[i], i))[:K])
        self.allowed += self.eps * top
        for j in range(BACKOFF + 1):
            lam = self.lam / 2 ** j if j < BACKOFF else 0.0
            l = sorted(range(len(p)), key=lambda i: (-(p[i] + lam * item[i]), -p[i], i))[:K]
            loss = top - u(l)
            if loss <= self.allowed - self.spent + 1e-12:
                break
        self.lam = self.lam * np.exp(ETA * (self.eps * top - loss) / (self.allowed / self.tau))
        self.spent += loss
        for k, i in enumerate(l):
            self.V = self.V + W[k] * self.S.B[rows[i]]
        return l


# ----------------------------------------------------------------------------- one sequence
def pack(t, S) -> dict:
    """Cached arrays of one turn: features, catalogue rows and the distinct group patterns."""
    B, inv = np.unique(S.B[t.rows], axis=0, return_inverse=True)
    B = B.astype(float)
    return {"f": features(t), "rows": t.rows, "B": B, "A": B / np.maximum(B.sum(axis=1, keepdims=True), 1.0), "inv": inv.ravel()}


def sequence(system: str, packed, rhos, S, strength: float) -> tuple:
    """(rows [turns x K], estimated utility given up / available) for one zero-ledger sequence."""
    budget, V = system in (GB, GBK), np.zeros(S.n_cells) if system == CR else V0 * S.m
    lam, allowed, spent, total, out = LAM1 if budget else strength, 0.0, 0.0, 0.0, []
    for tau, (t, p) in enumerate(zip(packed, rhos), 1):
        item = 0.0 if system == RK else (t["A"] @ shortfall(V, S))[t["inv"]] if system == CR else (t["B"] @ correction(V, S, tau))[t["inv"]]
        top = float(W @ -np.sort(-p)[:K])
        if budget:
            allowed += strength * top
        for j in range(BACKOFF + 1 if budget else 1):
            use = 0.0 if budget and j == BACKOFF else lam / 2 ** j
            l = np.lexsort((-p, -(p + use * item)))[:K]                            # remaining ties keep the backbone order
            loss = top - float(W @ p[l])
            if not budget or loss <= allowed - spent + 1e-12:
                break
        if budget and strength > 0:
            lam = lam * float(np.exp(ETA * (strength * top - loss) / (allowed / tau)))
        spent, total = spent + loss, total + top
        r = t["rows"][l]
        V = V + W @ S.B[r]
        out.append(r)
    return np.stack(out), spent / total


# ----------------------------------------------------------------------------- workers
_G = {}


def init(S, S3, turns, sets, smoke):
    _G.update(S=S, S3=S3, turns=turns, sets=sets, smoke=smoke, pack=[pack(t, S) for t in turns])


def fit_task(task):
    """Coefficients of one set of turns, fitted without the folds in `out`."""
    sub, out, use_kg = task
    ix = [i for j, f in enumerate(_G["sets"][sub]) if j not in out for i in f]
    F, at = fit_data([_G["turns"][i] for i in ix], _G["S"].row_of)
    return task, fit(F, at, use_kg), len(at)


def run_task(task):
    """All settings of one system on fold k: (key, vectors [settings x dims], rows [settings x turns x K], loss share)."""
    (sub, system, k, out), coef = task
    S, ix = _G["S"], _G["sets"][sub][k]
    P, T = [_G["pack"][i] for i in ix], [_G["turns"][i] for i in ix]
    rhos = [rho_of(t["f"], coef) for t in P]
    V, L, loss = [], [], []
    for s in grid(system, _G["smoke"]):
        R, x = sequence(system, P, rhos, S, s)
        res = rerank.RunResult([np.asarray(S.catalog)[r] for r in R], list(R), None, None)
        V.append(A.fold_vector(T, res, S, _G["S3"])); L.append(R.astype(np.int16)); loss.append(x)
    return task[0], np.stack(V), np.stack(L), np.array(loss)


def excluded(j: int, k: int) -> tuple:
    """Folds left out of the fit for the lists of fold k when fold j is evaluated."""
    return tuple(sorted({j, k}))


def tasks(subsets) -> tuple:
    """(fits, runs without coefficients)"""
    pairs = sorted({(k, excluded(j, k)) for j in range(A.N_FOLDS) for k in range(A.N_FOLDS)})
    fits = [(sub, o, kg) for sub in subsets for o in sorted({o for _, o in pairs}) for kg in (False, True)]
    return fits, [(sub, s, k, o) for sub in subsets for s in NEW for k, o in pairs if s != RK or o == (k,)]


def pick(res: dict, sub: str, system: str, v0, S, S3, j: int, r: float, smoke: bool):
    """Setting for fold j, chosen on the other folds with lists that never used fold j. None = backbone."""
    rest, g = [k for k in range(A.N_FOLDS) if k != j], grid(system, smoke)
    V = sum(res[sub, system, k, excluded(j, k)][0] for k in rest)
    return A.select(V, v0[rest].sum(axis=0), [1.0] * len(g), g, S, S3, r)


# ----------------------------------------------------------------------------- reading (20.5)
def reading(q: dict, margin: float) -> str:
    if q["d_F_n5"] <= -margin and q["d_F_n5_hi"] < 0 and q["p_holm"] < 0.05:
        return BETTER if q["d_Recall@10_lo"] > -A.RECALL_MARGIN else LOWER
    return WORSE if q["d_F_n5"] >= margin and q["d_F_n5_lo"] > 0 else NOT


def decision(reads: dict) -> str:
    """reads: {(backbone, turns): reading} for KGSF all, KBRD all and KBRD without near-flat turns."""
    ok = {k: v in (BETTER, LOWER) for k, v in reads.items()}
    a, b = ok["KGSF", "all"], ok["KBRD", "all"] and ok["KBRD", M.NEAR]
    return "Positive on both backbones" if a and b else f"Positive on {'KGSF' if a else 'KBRD'} only" if a or b else "Not an improvement over Cat-FairCo"
