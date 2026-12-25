#!/usr/bin/env python
"""Experiment 23.01 Step 1: read-only inspection of the catalog and fixed popularity schemes.

It reports:
  * the training-frequency distribution over all catalog items and over the
    items that have at least one accepted category label (22.16 loader rule);
  * for the fixed-threshold schemes S5 and S3 (no tie splitting), the
    comparable-category count |C+| and the supported (c, p) cell counts for
    n_min in {1, 3, 5, 10};
  * for n_min in {3, 5}, the share of items in each supported G_{c,p} that
    appear at least once in the frozen 22.27A test Top-500 candidate pools
    (the feasible coverage floor under candidate-pool constraint C1).

Definitions:
  G_{c,p} = {i : c in cats(i), level(i) = p}       M_{c,p} = |G_{c,p}|
  P_c     = {p : M_{c,p} >= n_min}                  C+ = {c : |P_c| >= 2}

Read-only: every input is opened for reading only. Outputs go to a new
directory, and the script refuses to overwrite an existing one.
Run: .venv/Scripts/python.exe 23_01_catalog_scheme_inspection.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CATALOG = ROOT / "catalog_audit_corrected.pkl"
PROFILES = ROOT / "results_category_audit/experiment_21_22A/catalog_item_category_profiles.csv"
TEST_TOP500 = ROOT / "results_final_test_m2/experiment_22_27A/kgsf_independent_test_top500.csv"
DEFAULT_OUT = ROOT / "results_revised_23/experiment_23_01_f1/step1_catalog_inspection"

# Fixed training-frequency thresholds: (label, lower bound inclusive, upper bound inclusive or None).
SCHEMES = {
    "S5": [("0", 0, 0), ("1", 1, 1), ("2-3", 2, 3), ("4-9", 4, 9), (">=10", 10, None)],
    "S3": [("0-1", 0, 1), ("2-5", 2, 5), (">=6", 6, None)],
}
NMIN_GRID = (1, 3, 5, 10)
COVERAGE_NMIN = (3, 5)


# ----------------------------------------------------------------------------- loaders
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def as_bool(value) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes"}


def parse_genres(value, delimiter):
    if pd.isna(value):
        return []
    return sorted({" ".join(t.strip().casefold().split())
                   for t in str(value).split(delimiter) if t.strip()})


def load_catalog_and_categories():
    """Same rule as 22_16_category_context_utility_calibration.load_metadata (re-implemented, not imported)."""
    with open(CATALOG, "rb") as f:
        meta = pickle.load(f)
    catalog = sorted(map(int, meta["movie_ids"]))
    freq = {int(k): int(v) for k, v in meta["freq_dict"].items()}
    if set(freq) != set(catalog):
        raise ValueError("freq_dict and movie_ids disagree")
    profiles = pd.read_csv(PROFILES)
    profiles["movie_entity_id"] = profiles.movie_entity_id.astype(int)
    if profiles.movie_entity_id.duplicated().any():
        raise ValueError("duplicate movie ids in category profiles")
    cats = {m: [] for m in catalog}
    cset = set(catalog)
    for row in profiles.itertuples(index=False):
        mid = int(row.movie_entity_id)
        if mid not in cset or str(row.identity_resolution_status).upper() == "IDENTITY_REVIEW_REQUIRED":
            continue
        acc = []
        if as_bool(row.imdb_genre_evidence) and not as_bool(row.imdb_conflicting_records):
            raw = row.imdb_genres
            if not pd.isna(raw):
                raw = str(raw)
                acc += parse_genres(raw, "|" if "|" in raw else ";")
        if as_bool(row.accepted_genre_evidence):
            acc += parse_genres(row.canonical_genres, ";")
        cats[mid] = sorted(set(acc))
    return meta, catalog, freq, cats


def level_of(f: int, scheme):
    for idx, (_, lo, hi) in enumerate(scheme):
        if f >= lo and (hi is None or f <= hi):
            return idx
    raise ValueError(f"frequency {f} not covered")


def build_cells(scheme, freq, cats):
    cells = defaultdict(list)
    for mid, cl in cats.items():
        p = level_of(freq[mid], scheme)
        for c in cl:
            cells[(c, p)].append(mid)
    return cells


def support(cells, nmin):
    by_c = defaultdict(list)
    for (c, p), items in cells.items():
        if len(items) >= nmin:
            by_c[c].append(p)
    Pc = {c: sorted(ps) for c, ps in by_c.items() if len(ps) >= 2}
    return by_c, Pc


def git_info():
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception as e:  # pragma: no cover
            return f"unavailable: {e}"
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "status_porcelain": run("status", "--porcelain")}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")

    meta, catalog, freq, cats = load_catalog_and_categories()
    labelled = [m for m in catalog if cats[m]]
    categories = sorted({c for m in labelled for c in cats[m]})

    # --- frequency distribution
    fa = pd.Series([freq[m] for m in catalog])
    fl = pd.Series([freq[m] for m in labelled])
    dist = (pd.DataFrame({"all_items": fa.value_counts(), "labelled_items": fl.value_counts()})
            .fillna(0).astype(int).sort_index().rename_axis("train_frequency").reset_index())
    def summ(s):
        return {"n": int(len(s)), "sum": int(s.sum()), "mean": float(s.mean()), "median": float(s.median()),
                "max": int(s.max()), "zero": int((s == 0).sum()), "one": int((s == 1).sum()),
                "q75": float(s.quantile(.75)), "q90": float(s.quantile(.90)), "q99": float(s.quantile(.99))}
    level_rows = []
    for sname, scheme in SCHEMES.items():
        for idx, (lab, _, _) in enumerate(scheme):
            level_rows.append({"scheme": sname, "level": idx, "label": lab,
                               "all_items": int(sum(level_of(freq[m], scheme) == idx for m in catalog)),
                               "labelled_items": int(sum(level_of(freq[m], scheme) == idx for m in labelled))})
    levels = pd.DataFrame(level_rows)

    # --- test Top-500 pool membership (union over events)
    pool = set()
    top = pd.read_csv(TEST_TOP500, usecols=["event_id", "top_movie_ids"])
    for s in top.top_movie_ids:
        pool.update(json.loads(s))
    pool &= set(catalog)

    support_rows, cell_rows, cov_rows = [], [], []
    for sname, scheme in SCHEMES.items():
        cells = build_cells(scheme, freq, cats)
        for nmin in NMIN_GRID:
            by_c, Pc = support(cells, nmin)
            covered = {m for c, ps in Pc.items() for p in ps for m in cells[(c, p)]}
            support_rows.append({
                "scheme": sname, "n_min": nmin, "labelled_categories": len(categories),
                "nonempty_cells": len(cells),
                "cells_with_M_ge_nmin": sum(len(v) >= nmin for v in cells.values()),
                "categories_with_ge1_supported_level": len(by_c),
                "C_plus": len(Pc),
                "supported_cells_in_C_plus": sum(len(ps) for ps in Pc.values()),
                "labelled_items_in_C_plus_cells": len(covered),
                "C_plus_categories": ";".join(sorted(Pc)),
            })
            for c, ps in sorted(Pc.items()):
                for p in ps:
                    items = cells[(c, p)]
                    inpool = sum(m in pool for m in items)
                    row = {"scheme": sname, "n_min": nmin, "category": c, "level": p,
                           "level_label": scheme[p][0], "M_cp": len(items),
                           "items_in_test_top500_pool": inpool, "pool_coverage": inpool / len(items)}
                    cell_rows.append(row)
            if nmin in COVERAGE_NMIN:
                cdf = pd.DataFrame([r for r in cell_rows if r["scheme"] == sname and r["n_min"] == nmin])
                for p, g in cdf.groupby("level"):
                    cov_rows.append({"scheme": sname, "n_min": nmin, "level": int(p), "level_label": scheme[p][0],
                                     "cells": len(g), "items": int(g.M_cp.sum()),
                                     "items_in_pool": int(g.items_in_test_top500_pool.sum()),
                                     "pooled_coverage": g.items_in_test_top500_pool.sum() / g.M_cp.sum(),
                                     "min_cell_coverage": g.pool_coverage.min(),
                                     "median_cell_coverage": g.pool_coverage.median(),
                                     "cells_with_zero_coverage": int((g.pool_coverage == 0).sum())})
                cov_rows.append({"scheme": sname, "n_min": nmin, "level": -1, "level_label": "ALL",
                                 "cells": len(cdf), "items": int(cdf.M_cp.sum()),
                                 "items_in_pool": int(cdf.items_in_test_top500_pool.sum()),
                                 "pooled_coverage": cdf.items_in_test_top500_pool.sum() / cdf.M_cp.sum(),
                                 "min_cell_coverage": cdf.pool_coverage.min(),
                                 "median_cell_coverage": cdf.pool_coverage.median(),
                                 "cells_with_zero_coverage": int((cdf.pool_coverage == 0).sum())})
    sup = pd.DataFrame(support_rows)
    cell_df = pd.DataFrame(cell_rows)
    cov = pd.DataFrame(cov_rows)

    a.out.mkdir(parents=True)
    dist.to_csv(a.out / "train_frequency_distribution.csv", index=False)
    levels.to_csv(a.out / "scheme_level_counts.csv", index=False)
    sup.to_csv(a.out / "scheme_support_counts.csv", index=False)
    cell_df.to_csv(a.out / "supported_cells_with_pool_coverage.csv", index=False)
    cov.to_csv(a.out / "pool_coverage_by_level.csv", index=False)
    manifest = {
        "experiment": "23.01_step1_catalog_scheme_inspection",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
        "git": git_info(),
        "read_only_inputs_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (CATALOG, PROFILES, TEST_TOP500)},
        "catalog_frequency_definition": meta.get("frequency_definition"),
        "legacy_quintile_definition": meta.get("quintile_definition"),
        "catalog_items": len(catalog), "labelled_items": len(labelled), "labelled_categories": len(categories),
        "frequency_summary_all": summ(fa), "frequency_summary_labelled": summ(fl),
        "test_top500_pool_union_items": len(pool), "test_events": int(len(top)),
        "schemes": {k: [x[0] for x in v] for k, v in SCHEMES.items()},
        "definitions": {"M_cp": "|G_cp|, G_cp = labelled items with category c in fixed level p",
                        "P_c": "levels with M_cp >= n_min", "C_plus": "categories with |P_c| >= 2",
                        "pool_coverage": "share of G_cp items appearing in >= 1 frozen 22.27A test Top-500 pool"},
        "category_loader": "re-implementation of 22.16 load_metadata (identity-review items excluded)",
        "outputs": sorted(p.name for p in a.out.iterdir()) + ["experiment_manifest.json"],
    }
    (a.out / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(f"catalog={len(catalog)} labelled={len(labelled)} categories={len(categories)} pool_union={len(pool)}")
    print("freq summary all:", manifest["frequency_summary_all"])
    print("freq summary labelled:", manifest["frequency_summary_labelled"])
    print(levels.to_string(index=False))
    print(sup.drop(columns="C_plus_categories").to_string(index=False))
    print(cov.to_string(index=False))
    print(f"Output: {a.out}")


if __name__ == "__main__":
    main()
