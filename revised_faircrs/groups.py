"""Fixed popularity levels, intrinsic merit and comparable-category structure.

Definitions (Revised Section 3):
    pi(i)    = fixed level of item i from its training frequency (no tie splitting)
    G_{c,p}  = {i : c in C(i), pi(i) = p},   M_{c,p} = |G_{c,p}|
    P_c      = {p : M_{c,p} >= n_min},       C+ = {c : |P_c| >= 2}
    m_{c,p}  = M_{c,p} / sum_{q in P_c} M_{c,q}

The structure depends only on (training frequency, accepted categories, scheme,
n_min). It never sees scores, KG ranks or the eligibility threshold tau_q.
"""
from __future__ import annotations

import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMES = {
    "S3": (("0-1", 0, 1), ("2-5", 2, 5), (">=6", 6, None)),
    "S5": (("0", 0, 0), ("1", 1, 1), ("2-3", 2, 3), ("4-9", 4, 9), (">=10", 10, None)),
}


def level_of(freq: int, scheme) -> int:
    """Map a training frequency to its fixed level; equal frequencies always share a level."""
    for idx, (_, lo, hi) in enumerate(scheme):
        if freq >= lo and (hi is None or freq <= hi):
            return idx
    raise ValueError(f"frequency {freq} not covered by scheme")


# ----------------------------------------------------------------------------- catalog loading
def _as_bool(value) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes"}


def _parse_genres(value, delimiter):
    if pd.isna(value):
        return []
    return sorted({" ".join(t.strip().casefold().split())
                   for t in str(value).split(delimiter) if t.strip()})


def load_catalog(catalog_pkl: Path, profiles_csv: Path):
    """Return (catalog ids, train frequency, accepted categories) using the 22.16 loader rule."""
    with open(catalog_pkl, "rb") as f:
        meta = pickle.load(f)
    catalog = sorted(map(int, meta["movie_ids"]))
    freq = {int(k): int(v) for k, v in meta["freq_dict"].items()}
    if set(freq) != set(catalog):
        raise ValueError("freq_dict and movie_ids disagree")
    prof = pd.read_csv(profiles_csv)
    prof["movie_entity_id"] = prof.movie_entity_id.astype(int)
    if prof.movie_entity_id.duplicated().any():
        raise ValueError("duplicate movie ids in category profiles")
    cset = set(catalog)
    cats = {m: [] for m in catalog}
    for row in prof.itertuples(index=False):
        mid = int(row.movie_entity_id)
        if mid not in cset or str(row.identity_resolution_status).upper() == "IDENTITY_REVIEW_REQUIRED":
            continue
        acc = []
        if _as_bool(row.imdb_genre_evidence) and not _as_bool(row.imdb_conflicting_records):
            raw = row.imdb_genres
            if not pd.isna(raw):
                raw = str(raw)
                acc += _parse_genres(raw, "|" if "|" in raw else ";")
        if _as_bool(row.accepted_genre_evidence):
            acc += _parse_genres(row.canonical_genres, ";")
        cats[mid] = sorted(set(acc))
    return catalog, freq, cats


# ----------------------------------------------------------------------------- structure
@dataclass
class Structure:
    """Comparable cells of one (scheme, n_min) choice, indexed for fast ledger arithmetic."""
    scheme_name: str
    n_min: int
    catalog: list
    row_of: dict                 # movie id -> catalog row
    level: np.ndarray            # level per catalog row
    cells: list                  # [(category, level)] over c in C+, p in P_c
    cell_cat: np.ndarray         # category index of each cell
    categories: list             # C+ (sorted)
    P: dict                      # category -> sorted supported levels
    M: np.ndarray                # M_{c,p} per cell
    m: np.ndarray                # m_{c,p} per cell
    members: list                # catalog rows per cell
    B: np.ndarray                # membership (n_catalog x n_cells), 0/1
    Abar: np.ndarray             # row-normalised membership: mean over an item's comparable cells
    all_cells_M: dict = field(default_factory=dict)  # every non-empty (c, p) -> M (before n_min)

    @property
    def n_cells(self):
        return len(self.cells)

    def category_sum(self, v: np.ndarray) -> np.ndarray:
        """Per-cell broadcast of the category total of a per-cell vector."""
        tot = np.bincount(self.cell_cat, weights=v, minlength=len(self.categories))
        return tot[self.cell_cat]


def build_structure(catalog, freq, cats, scheme_name: str = "S3", n_min: int = 5) -> Structure:
    scheme = SCHEMES[scheme_name]
    row_of = {m: r for r, m in enumerate(catalog)}
    level = np.array([level_of(freq[m], scheme) for m in catalog], dtype=int)
    groups = defaultdict(list)
    for m in catalog:
        for c in cats.get(m, []):
            groups[(c, int(level[row_of[m]]))].append(row_of[m])
    by_c = defaultdict(list)
    for (c, p), rows in groups.items():
        if len(rows) >= n_min:
            by_c[c].append(p)
    P = {c: sorted(ps) for c, ps in by_c.items() if len(ps) >= 2}
    categories = sorted(P)
    cells = [(c, p) for c in categories for p in P[c]]
    cell_cat = np.array([categories.index(c) for c, _ in cells], dtype=int)
    M = np.array([len(groups[k]) for k in cells], dtype=float)
    Mc = np.bincount(cell_cat, weights=M)[cell_cat]
    m = M / Mc
    B = np.zeros((len(catalog), len(cells)))
    for k, cell in enumerate(cells):
        B[groups[cell], k] = 1.0
    cnt = B.sum(axis=1, keepdims=True)
    Abar = np.divide(B, cnt, out=np.zeros_like(B), where=cnt > 0)
    return Structure(scheme_name, n_min, list(catalog), row_of, level, cells, cell_cat, categories, P,
                     M, m, [np.array(groups[k], dtype=int) for k in cells], B, Abar,
                     {k: len(v) for k, v in groups.items()})


@dataclass
class GlobalStructure:
    """N2 ablation: one global ledger over the scheme's levels, merit = catalog level counts."""
    level: np.ndarray
    M: np.ndarray
    m: np.ndarray
    B: np.ndarray
    Abar: np.ndarray
    cell_cat: np.ndarray

    @property
    def n_cells(self):
        return len(self.M)

    def category_sum(self, v):
        return np.full_like(v, v.sum())


def build_global_structure(catalog, freq, scheme_name: str = "S3") -> GlobalStructure:
    scheme = SCHEMES[scheme_name]
    level = np.array([level_of(freq[m], scheme) for m in catalog], dtype=int)
    n = len(scheme)
    B = np.zeros((len(catalog), n))
    B[np.arange(len(catalog)), level] = 1.0
    M = B.sum(axis=0)
    return GlobalStructure(level, M, M / M.sum(), B, B.copy(), np.zeros(n, dtype=int))
