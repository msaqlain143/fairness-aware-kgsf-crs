"""23.21 helpers: 104 settings for each baseline (Amendment 4, Section 18.4; additive module)."""
from __future__ import annotations

import numpy as np

from . import ablation_2310 as A, movielens_2313 as M, tradeoff_2311 as T

_logit = np.linspace(np.log(.002 / .998), np.log(.995 / .005), 91)
_gamma = tuple(sorted({*M.GAMMAS, *map(float, 1 / (1 + np.exp(-_logit)))}))
GRID = {T.GF: tuple(sorted({*M.LAMS, *map(float, np.geomspace(.0025, 1024, 78))})), T.XC: _gamma, T.XP: _gamma}
BASE = (T.XC, T.XP, T.GF)
CHUNK = 4
_G = {}


def init(full, S, S3, G, sets, grid):
    GRID.update(grid)                                      # the parent may use a small grid (smoke run)
    pools = [T.prepare(t, S, G) for t in full]
    _G.update(S=S, S3=S3, G=G, folds={(sub, k): [[pools[i][k] for i in f] for f in fs] for sub, fs in sets.items() for k in (0, 1)})


def run_chunk(task):
    """(system, sub, first setting) -> vectors [settings x folds x dims] and rows per fold."""
    s, sub, a = task
    V, L = [], []
    for g in GRID[s][a:a + CHUNK]:
        res = [(f, T.run_system(s, f, _G["S"], _G["G"], 1.0, g)) for f in _G["folds"][sub, int(s in T.LEVEL_LAYOUT)]]
        V.append([A.fold_vector(f, r, _G["S"], _G["S3"]) for f, r in res])
        L.append([np.stack(r.rows).astype(np.int16) for _, r in res])
    return task, np.array(V), L
