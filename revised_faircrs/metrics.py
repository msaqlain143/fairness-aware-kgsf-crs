"""Revised fairness metric F(L), diagnostics and utility.

Given item exposure x_i(L) = sum_tau sum_k w(k) 1[L_tau(k) = i], w(k) = 1/log2(1+k):
    E_{c,p} = sum_{i in G_{c,p}} x_i,   E_c = sum_{p in P_c} E_{c,p}
    C_L+    = {c in C+ : E_c > 0}
    e_{c,p} = E_{c,p} / E_c,  theta_{c,p} = e_{c,p} / m_{c,p}
    D_c(L)  = sum_p (e_{c,p} - m_{c,p})^2 / m_{c,p}  (Pearson chi^2 divergence)
    F(L)    = mean_{c in C_L+} D_c(L)
"""
from __future__ import annotations

import math

import numpy as np

K = 10
W = np.array([1.0 / math.log2(1 + k) for k in range(1, K + 1)])


def chi2_divergence(e: np.ndarray, m: np.ndarray) -> float:
    return float(np.sum((e - m) ** 2 / m))


def gini(x: np.ndarray) -> float:
    """Gini of a non-negative vector (zeros included); NaN when the total is zero."""
    x = np.asarray(x, dtype=float)
    n, s = len(x), x.sum()
    if n == 0 or s <= 0:
        return float("nan")
    xs = np.sort(x)
    return float(2.0 * np.sum(np.arange(1, n + 1) * xs) / (n * s) - (n + 1) / n)


def item_exposure(lists, row_of, n_items) -> np.ndarray:
    x = np.zeros(n_items)
    for lst in lists:
        for k, mid in enumerate(lst):
            x[row_of[int(mid)]] += W[k]
    return x


def category_terms(E_cell: np.ndarray, S) -> dict:
    """Per-category D_c and theta_min from per-cell exposure (structure S)."""
    out = {}
    for ci, c in enumerate(S.categories):
        idx = np.flatnonzero(S.cell_cat == ci)
        Ec = E_cell[idx].sum()
        if Ec <= 0:
            out[c] = {"in_C_L_plus": False, "D_c": float("nan"), "theta_min": float("nan"), "E_c": 0.0}
            continue
        e = E_cell[idx] / Ec
        th = e / S.m[idx]
        out[c] = {"in_C_L_plus": True, "D_c": chi2_divergence(e, S.m[idx]), "theta_min": float(th.min()),
                  "E_c": float(Ec)}
    return out


def evaluate_fairness(x: np.ndarray, S, base_terms: dict | None = None) -> dict:
    """Full revised-metric summary for item exposure x under structure S."""
    E = x @ S.B
    terms = category_terms(E, S)
    inC = [c for c, t in terms.items() if t["in_C_L_plus"]]
    F = float(np.mean([terms[c]["D_c"] for c in inC])) if inC else float("nan")
    ginis = [gini(x[S.members[k]]) for k in range(S.n_cells) if terms[S.cells[k][0]]["in_C_L_plus"]]
    res = {
        "C_plus": len(S.categories), "C_L_plus": len(inC),
        "coverage": len(inC) / len(S.categories) if S.categories else float("nan"),
        "F": F,
        "mean_theta_min": float(np.mean([terms[c]["theta_min"] for c in inC])) if inC else float("nan"),
        "worst_theta_min": float(np.min([terms[c]["theta_min"] for c in inC])) if inC else float("nan"),
        "zero_exposure_cells": int(np.sum(E == 0)), "cells": S.n_cells,
        "mean_gini": float(np.nanmean(ginis)) if np.any(np.isfinite(ginis)) else float("nan"),
        "terms": terms,
    }
    if base_terms is not None:
        res.update(common_set(terms, base_terms))
    return res


def common_set(terms: dict, base_terms: dict) -> dict:
    """F on C_{L0}+ ∩ C_L+ for system and baseline, and the % reduction vs the baseline."""
    common = sorted(c for c in terms if terms[c]["in_C_L_plus"] and base_terms.get(c, {}).get("in_C_L_plus"))
    if not common:
        return {"common_categories": 0, "F_common": float("nan"), "F_common_A0": float("nan"),
                "reduction_pct": float("nan")}
    f1 = float(np.mean([terms[c]["D_c"] for c in common]))
    f0 = float(np.mean([base_terms[c]["D_c"] for c in common]))
    return {"common_categories": len(common), "F_common": f1, "F_common_A0": f0,
            "reduction_pct": 100.0 * (f0 - f1) / f0 if f0 > 0 else float("nan")}


def pair_utility(lst, target):
    """(hit, ndcg, rr) of one (turn, target) pair against the turn's displayed list."""
    lst = [int(v) for v in lst]
    if int(target) not in lst:
        return 0.0, 0.0, 0.0
    r = lst.index(int(target)) + 1
    return 1.0, 1.0 / math.log2(r + 1), 1.0 / r
