#!/usr/bin/env python
"""Experiment 23.01 F1: read-only re-scoring of frozen 22.35 slates.

No training, retrieval, reranking or parameter search. It reads the frozen
22.35J independent-test outputs (and, as a supplement, the frozen 22.35F
held-out validation slates) and computes two analyses.

Analysis A: exact D1 decomposition of the old 22.35 objective
    For each active category c, with p_g = R_g / R_c and rho_g = E_g / R_g,
        V_c = Var_p(rho) = (E_c / R_c)^2 * chi2(e_c || p_c),
        chi2(e || p) = sum_g (e_g - p_g)^2 / p_g,   e_g = E_g / E_c.
    The identity is verified on every category in the 22.35J exposure ledger.
    The old L_fair = mean_c V_c is then split into a "volume" effect
    (E_c/R_c)^2 and a "shape" effect chi2, using a two-factor Shapley split
    that sums exactly to L(A) - L(A0).

Analysis B: revised Section 3 metric F(L) on the existing slates (test only)
    * One displayed list per unique turn (conv_id, source_record_index), in
      ascending source_record_index order. Where a system showed different
      Top-10 lists for one turn, the "first" rule keeps the list of the
      smallest event_id and the "last" rule keeps the largest. An
      "event_level" reference (old duplication: one list per (turn, target))
      is also reported.
    * Test-only exposure x_i(L) = sum_t sum_k w(k) 1[L_t(k) = i],
      w(k) = 1 / log2(1 + k). No validation history is added.
    * Fixed popularity levels from train frequency (no tie splitting):
          S5: {0},{1},{2-3},{4-9},{>=10}      S3: {0-1},{2-5},{>=6}
      G_{c,p} = labelled items with category c at level p, M_{c,p} = |G_{c,p}|,
      static P_c = {p : M_{c,p} >= n_min}, C+ = {c : |P_c| >= 2}.
    * E_{c,p} = sum_{i in G_{c,p}} x_i;  e_{c,p} = E_{c,p} / sum_{P_c} E;
      m_{c,p} = M_{c,p} / sum_{P_c} M;  C_L+ = {c in C+ : sum_{P_c} E > 0}.
      D_c(L) = sum_{p in P_c} (e_{c,p} - m_{c,p})^2 / m_{c,p}  (Pearson chi^2)
      F(L)   = mean_{c in C_L+} D_c(L);  coverage = |C_L+| / |C+|.
      Common-set F on C_{L0}+ ∩ C_L+ (L0 = A0), with % reduction vs A0.
      theta_c^min(L) = min_{p in P_c} e_{c,p} / m_{c,p}.
      Gini_{c,p}(L) = Gini of x_i over G_{c,p} (cells with zero exposure are
      counted separately, because the Gini is undefined there).
    * Utility (Recall@10 = HR@10 for a single target, NDCG@10, MRR@10) is
      scored for every (turn, target) pair against the turn's deduplicated list.

Outputs go to a new directory, and the script refuses to overwrite one.
Run: .venv/Scripts/python.exe 23_01_f1_rescore_frozen_slates.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
P = {
    "catalog": ROOT / "catalog_audit_corrected.pkl",
    "profiles": ROOT / "results_category_audit/experiment_21_22A/catalog_item_category_profiles.csv",
    "test_events": ROOT / "results_final_test_m2/experiment_22_35J/independent_test_event_results.csv",
    "test_ledger": ROOT / "results_final_test_m2/experiment_22_35J/independent_test_exposure_ledger.csv",
    "test_summary": ROOT / "results_final_test_m2/experiment_22_35J/independent_test_system_comparison.csv",
    "test_manifest": ROOT / "results_final_test_m2/experiment_22_27A/kgsf_independent_test_event_manifest.csv",
    "val_events": ROOT / "results_corrected/experiment_22_35/validated_fairness_evaluation_run_20261121/event_level_system_comparisons.csv",
    "val_cells": ROOT / "results_corrected/experiment_22_35/validated_fairness_evaluation_run_20261121/cumulative_fairness_cells.csv",
    "val_manifest": ROOT / "results_corrected/experiment_22_35/kgsf_validation/kgsf_validation_event_manifest.csv",
}
DEFAULT_OUT = ROOT / "results_revised_23/experiment_23_01_f1/f1_rescore"
EPS_OLD = 1e-12  # epsilon used by 22.35F/J in rho = E / (R + eps)
SCHEMES = {
    "S5": [("0", 0, 0), ("1", 1, 1), ("2-3", 2, 3), ("4-9", 4, 9), (">=10", 10, None)],
    "S3": [("0-1", 0, 1), ("2-5", 2, 5), (">=6", 6, None)],
}
NMIN = (3, 5)
SYSTEMS = [("A0_KGSF", "R0_filtered", "A0"), ("A1_22_16", "R0_filtered", "A1"),
           ("A2_22_18", "R0_filtered", "A2"), ("A3_KG_FairCRS", "R0_filtered", "A3-R0"),
           ("A3_KG_FairCRS", "R1_raw", "A3-R1")]
LABEL = {(s, v): lab for s, v, lab in SYSTEMS}


# ----------------------------------------------------------------------------- utilities
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_info():
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception as e:  # pragma: no cover
            return f"unavailable: {e}"
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "status_porcelain": run("status", "--porcelain")}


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


def load_catalog():
    """Catalog, train frequency and accepted categories (22.16 load_metadata rule, re-implemented)."""
    with open(P["catalog"], "rb") as f:
        meta = pickle.load(f)
    catalog = sorted(map(int, meta["movie_ids"]))
    freq = {int(k): int(v) for k, v in meta["freq_dict"].items()}
    prof = pd.read_csv(P["profiles"])
    prof["movie_entity_id"] = prof.movie_entity_id.astype(int)
    cset = set(catalog)
    cats = {m: [] for m in catalog}
    for row in prof.itertuples(index=False):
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
    return catalog, freq, cats


def level_of(f, scheme):
    for idx, (_, lo, hi) in enumerate(scheme):
        if f >= lo and (hi is None or f <= hi):
            return idx
    raise ValueError(f)


def gini(x: np.ndarray) -> float:
    n = len(x)
    s = x.sum()
    if n == 0 or s <= 0:
        return float("nan")
    xs = np.sort(x)
    return float(2.0 * np.sum(np.arange(1, n + 1) * xs) / (n * s) - (n + 1) / n)


def pct(new, base):
    return float("nan") if (base is None or not np.isfinite(base) or base == 0) else 100.0 * (new - base) / base


# ----------------------------------------------------------------------------- Analysis A
def d1_decompose(cells: pd.DataFrame, keys: list[str]):
    """Per-category identity check and volume/shape factors from a 22.35 proposal-cell table."""
    rows = []
    for key, g in cells.groupby(keys + ["category"], sort=True):
        R, E = g.R_cg.to_numpy(float), g.E_cg.to_numpy(float)
        n_active = int(g.active_category_count.iloc[0])
        Rc, Ec = R.sum(), E.sum()
        p = R / Rc
        rho = E / (R + EPS_OLD)
        mu = float(np.sum(p * rho))
        v_recomputed = float(np.sum(p * (rho - mu) ** 2))
        v_recorded = float(g.category_variance_contribution.iloc[0]) * n_active
        vol = (Ec / Rc) ** 2
        if Ec > 0:
            e = E / Ec
            chi2 = float(np.sum((e - p) ** 2 / p))
            ident = vol * chi2
        else:
            chi2, ident = float("nan"), 0.0
        rows.append(dict(zip(keys + ["category"], key if isinstance(key, tuple) else (key,)),
                         groups=len(g), active_category_count=n_active, R_c=Rc, E_c=Ec,
                         V_c_recorded=v_recorded, V_c_recomputed=v_recomputed,
                         volume_factor=vol, chi2_e_vs_p=chi2, volume_times_chi2=ident,
                         abs_identity_residual=abs(v_recomputed - ident),
                         rel_identity_residual=abs(v_recomputed - ident) / max(v_recomputed, 1e-300),
                         abs_recorded_vs_recomputed=abs(v_recorded - v_recomputed)))
    return pd.DataFrame(rows)


def d1_contrast(dec: pd.DataFrame, base: str, extra_keys: list[str]):
    """System-level macro factors and an exact two-factor Shapley split of L(A) - L(A0)."""
    cat_rows, sys_rows = [], []
    for ek, grp in (dec.groupby(extra_keys) if extra_keys else [((), dec)]):
        ek = ek if isinstance(ek, tuple) else (ek,)
        b = grp[grp.system_label == base].set_index("category")
        for lab, s in grp.groupby("system_label", sort=False):
            s = s.set_index("category")
            common = sorted(set(b.index) & set(s.index))
            valid = [c for c in common if np.isfinite(b.chi2_e_vs_p[c]) and np.isfinite(s.chi2_e_vs_p[c])]
            for c in common:
                cat_rows.append(dict(zip(extra_keys, ek), system_label=lab, category=c,
                                     V_c_A0=b.V_c_recomputed[c], V_c=s.V_c_recomputed[c],
                                     V_c_pct_change=pct(s.V_c_recomputed[c], b.V_c_recomputed[c]),
                                     volume_A0=b.volume_factor[c], volume=s.volume_factor[c],
                                     volume_pct_change=pct(s.volume_factor[c], b.volume_factor[c]),
                                     chi2_A0=b.chi2_e_vs_p[c], chi2=s.chi2_e_vs_p[c],
                                     chi2_pct_change=pct(s.chi2_e_vs_p[c], b.chi2_e_vs_p[c])))
            n = len(common)
            v0, c0 = b.volume_factor[valid].to_numpy(), b.chi2_e_vs_p[valid].to_numpy()
            v1, c1 = s.volume_factor[valid].to_numpy(), s.chi2_e_vs_p[valid].to_numpy()
            # Mean over the full common active set (categories with E_c = 0 contribute V_c = 0).
            L = lambda v, c: float(np.sum(v * c) / n)  # noqa: E731
            L00, L11, L10, L01 = L(v0, c0), L(v1, c1), L(v1, c0), L(v0, c1)
            vol_eff = 0.5 * ((L10 - L00) + (L11 - L01))
            shape_eff = 0.5 * ((L01 - L00) + (L11 - L10))
            Lrec_b = float(b.V_c_recomputed[common].mean())
            Lrec_s = float(s.V_c_recomputed[common].mean())
            sys_rows.append(dict(zip(extra_keys, ek), system_label=lab, common_active_categories=n,
                                 categories_with_zero_exposure=n - len(valid),
                                 L_fair_A0=Lrec_b, L_fair=Lrec_s, L_fair_pct_change=pct(Lrec_s, Lrec_b),
                                 macro_volume_A0=float(b.volume_factor[common].mean()),
                                 macro_volume=float(s.volume_factor[common].mean()),
                                 macro_volume_pct_change=pct(s.volume_factor[common].mean(), b.volume_factor[common].mean()),
                                 macro_chi2_A0=float(np.mean(c0)), macro_chi2=float(np.mean(c1)),
                                 macro_chi2_pct_change=pct(np.mean(c1), np.mean(c0)),
                                 median_cat_volume_pct_change=float(np.median([pct(a, z) for a, z in zip(v1, v0)])),
                                 median_cat_chi2_pct_change=float(np.median([pct(a, z) for a, z in zip(c1, c0)])),
                                 L_counterfactual_A3volume_A0shape=L10, L_counterfactual_A0volume_A3shape=L01,
                                 shapley_volume_effect=vol_eff, shapley_shape_effect=shape_eff,
                                 shapley_total=vol_eff + shape_eff, delta_L=L11 - L00,
                                 shape_share_of_delta_pct=100.0 * shape_eff / (L11 - L00) if L11 != L00 else float("nan")))
    out = pd.DataFrame(sys_rows)
    if len(out):  # volume share + shape share = 100 (the Shapley terms sum exactly to delta)
        out["volume_share_of_delta_pct"] = 100.0 * out.shapley_volume_effect / out.delta_L.replace(0, np.nan)
    return pd.DataFrame(cat_rows), out


# ----------------------------------------------------------------------------- Analysis B
def load_slates(split):
    if split == "test":
        ev = pd.read_csv(P["test_events"], usecols=["system", "variant", "event_id", "conv_id",
                                                    "target_movie_id", "HR@10", "NDCG@10", "MRR@10",
                                                    "top10_movie_ids"])
        man = pd.read_csv(P["test_manifest"])
        ev = ev.merge(man[["event_id", "source_record_index", "target_movie_id"]],
                      on="event_id", how="left", suffixes=("", "_manifest"), validate="many_to_one")
        if (ev.target_movie_id != ev.target_movie_id_manifest).any():
            raise ValueError("test target mismatch between 22.35J and 22.27A manifest")
        ev = ev.drop(columns="target_movie_id_manifest")
    else:
        ev = pd.read_csv(P["val_events"])
        ev = ev[ev.split == "heldout"].rename(columns={"hit10": "HR@10", "ndcg10": "NDCG@10", "mrr10": "MRR@10"})
        man = pd.read_csv(P["val_manifest"])
        ev = ev.merge(man[["event_id", "conv_id", "source_record_index", "target_movie_id"]],
                      on=["event_id", "conv_id"], how="left", validate="many_to_one")
    if ev.source_record_index.isna().any():
        raise ValueError(f"{split}: events without source_record_index")
    ev["source_record_index"] = ev.source_record_index.astype(int)
    ev["top10"] = ev.top10_movie_ids.map(json.loads)
    ev["system_label"] = [LABEL[(s, v)] for s, v in zip(ev.system, ev.variant)]
    # A turn must map to exactly one conversation.
    if ev.groupby("source_record_index").conv_id.nunique().max() != 1:
        raise ValueError(f"{split}: source_record_index spans conversations")
    return ev


def displayed_lists(ev_sys: pd.DataFrame, rule: str):
    """Return (turn-level frame with one list per unit, pair-level frame with each pair's scoring list)."""
    e = ev_sys.sort_values(["source_record_index", "event_id"])
    if rule == "event_level":
        units = e[["source_record_index", "event_id", "top10"]].copy()
        pairs = e.assign(scoring_list=e.top10)
        return units, pairs
    pick = e.groupby("source_record_index").event_id.transform("min" if rule == "first" else "max")
    units = e[e.event_id == pick][["source_record_index", "event_id", "top10"]].sort_values("source_record_index")
    lut = dict(zip(units.source_record_index, units.top10))
    pairs = e.assign(scoring_list=e.source_record_index.map(lut))
    return units, pairs


def exposure(units: pd.DataFrame) -> dict[int, float]:
    x = defaultdict(float)
    for lst in units.top10:
        for k, mid in enumerate(lst, 1):
            x[int(mid)] += 1.0 / math.log2(1 + k)
    return x


def utility(pairs: pd.DataFrame):
    hr = nd = mr = 0.0
    for t, lst in zip(pairs.target_movie_id, pairs.scoring_list):
        try:
            r = lst.index(int(t)) + 1
        except ValueError:
            continue
        hr += 1.0
        nd += 1.0 / math.log2(r + 1)
        mr += 1.0 / r
    n = len(pairs)
    return hr / n, nd / n, mr / n


def static_structure(scheme, nmin, freq, cats):
    cells = defaultdict(list)
    for mid, cl in cats.items():
        p = level_of(freq[mid], scheme)
        for c in cl:
            cells[(c, p)].append(mid)
    by_c = defaultdict(list)
    for (c, p), items in cells.items():
        if len(items) >= nmin:
            by_c[c].append(p)
    Pc = {c: sorted(ps) for c, ps in by_c.items() if len(ps) >= 2}
    return cells, Pc


def revised_metric(x, cells, Pc):
    cat_rows, cell_rows = {}, []
    for c, ps in sorted(Pc.items()):
        M = np.array([len(cells[(c, p)]) for p in ps], float)
        Ecp = np.array([sum(x.get(i, 0.0) for i in cells[(c, p)]) for p in ps], float)
        m = M / M.sum()
        Ec = Ecp.sum()
        if Ec > 0:
            e = Ecp / Ec
            D = float(np.sum((e - m) ** 2 / m))
            ratio = e / m
            theta = float(ratio.min())
        else:
            e = np.full_like(m, np.nan)
            D, ratio, theta = float("nan"), np.full_like(m, np.nan), float("nan")
        cat_rows[c] = {"category": c, "levels": len(ps), "M_c": int(M.sum()), "E_c": Ec,
                       "in_C_L_plus": Ec > 0, "D_c": D, "theta_min": theta,
                       "theta_argmin_level": int(ps[int(np.nanargmin(ratio))]) if Ec > 0 else -1}
        for j, p in enumerate(ps):
            xs = np.array([x.get(i, 0.0) for i in cells[(c, p)]], float)
            cell_rows.append({"category": c, "level": p, "M_cp": int(M[j]), "m_cp": m[j], "E_cp": Ecp[j],
                              "e_cp": e[j], "exposure_to_merit_ratio": ratio[j],
                              "items_with_exposure": int((xs > 0).sum()), "gini_within_cell": gini(xs)})
    return cat_rows, cell_rows


def summarise(cat_rows, cell_rows, nC):
    cat = pd.DataFrame(cat_rows.values())
    cl = cat[cat.in_C_L_plus]
    cells = pd.DataFrame(cell_rows)
    cells_in = cells[cells.category.isin(cl.category)]
    worst = cl.loc[cl.theta_min.idxmin()] if len(cl) else None
    return {
        "C_plus": nC, "C_L_plus": int(len(cl)), "category_coverage": len(cl) / nC if nC else float("nan"),
        "F": float(cl.D_c.mean()) if len(cl) else float("nan"),
        "macro_theta_min": float(cl.theta_min.mean()) if len(cl) else float("nan"),
        "worst_theta_min": float(worst.theta_min) if worst is not None else float("nan"),
        "worst_theta_category": worst.category if worst is not None else "",
        "categories_theta_min_zero": int((cl.theta_min == 0).sum()),
        "supported_cells": int(len(cells)),
        "cells_zero_exposure": int((cells.E_cp == 0).sum()),
        "macro_gini_within_cell": float(cells_in.gini_within_cell.mean(skipna=True)),
        "cells_gini_defined": int(cells_in.gini_within_cell.notna().sum()),
    }


def analysis_b(split, ev, freq, cats):
    rules = ["first", "last", "event_level"]
    summary, cat_out, cell_out, util_out, dedup = [], [], [], [], []
    per_sys = {lab: ev[ev.system_label == lab] for _, _, lab in SYSTEMS}
    # dedup audit
    for lab, d in per_sys.items():
        k = d.groupby("source_record_index").top10_movie_ids.nunique()
        conflict = set(k[k > 1].index)
        f_units, f_pairs = displayed_lists(d, "first")
        l_units, l_pairs = displayed_lists(d, "last")
        dedup.append({"split": split, "system_label": lab, "events": len(d), "unique_turns": int(len(k)),
                      "conversations": int(d.conv_id.nunique()),
                      "multi_target_turns": int((d.groupby("source_record_index").size() > 1).sum()),
                      "conflicting_turns": len(conflict),
                      "events_in_conflicting_turns": int(d.source_record_index.isin(conflict).sum()),
                      "pairs_rescored_first": int(sum(a != b for a, b in zip(f_pairs.top10, f_pairs.scoring_list))),
                      "pairs_rescored_last": int(sum(a != b for a, b in zip(l_pairs.top10, l_pairs.scoring_list)))})
    # utility + exposure per rule
    xs = {}
    for rule in rules:
        for lab, d in per_sys.items():
            units, pairs = displayed_lists(d, rule)
            xs[(rule, lab)] = exposure(units)
            r10, n10, m10 = utility(pairs)
            util_out.append({"split": split, "dedup_rule": rule, "system_label": lab, "pairs": len(pairs),
                             "display_units": len(units), "Recall@10": r10, "NDCG@10": n10, "MRR@10": m10,
                             "orig_22_35_HR@10": float(d["HR@10"].mean()),
                             "orig_22_35_NDCG@10": float(d["NDCG@10"].mean()),
                             "orig_22_35_MRR@10": float(d["MRR@10"].mean())})
    for sname, scheme in SCHEMES.items():
        for nmin in NMIN:
            cells, Pc = static_structure(scheme, nmin, freq, cats)
            for rule in rules:
                res = {}
                for _, _, lab in SYSTEMS:
                    cr, clr = revised_metric(xs[(rule, lab)], cells, Pc)
                    res[lab] = (cr, clr, summarise(cr, clr, len(Pc)))
                    tag = {"split": split, "dedup_rule": rule, "scheme": sname, "n_min": nmin, "system_label": lab}
                    cat_out += [{**tag, **r} for r in cr.values()]
                    cell_out += [{**tag, **r} for r in clr]
                base = {c for c, r in res["A0"][0].items() if r["in_C_L_plus"]}
                for lab, (cr, _, s) in res.items():
                    mine = {c for c, r in cr.items() if r["in_C_L_plus"]}
                    common = sorted(base & mine)
                    F0 = float(np.mean([res["A0"][0][c]["D_c"] for c in common])) if common else float("nan")
                    F1 = float(np.mean([cr[c]["D_c"] for c in common])) if common else float("nan")
                    summary.append({"split": split, "dedup_rule": rule, "scheme": sname, "n_min": nmin,
                                    "system_label": lab, **s, "common_categories": len(common),
                                    "F_common": F1, "F_common_A0": F0,
                                    "F_common_reduction_vs_A0_pct": -pct(F1, F0)})
    return (pd.DataFrame(summary), pd.DataFrame(cat_out), pd.DataFrame(cell_out),
            pd.DataFrame(util_out), pd.DataFrame(dedup))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--skip-validation", action="store_true", help="skip the supplementary 22.35F held-out split")
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    missing = [str(p) for p in P.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"MISSING locally: {missing}")
    hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in P.values()}

    catalog, freq, cats = load_catalog()
    n_lab = sum(bool(v) for v in cats.values())
    if len(catalog) != 6924 or n_lab != 568:
        raise ValueError(f"unexpected catalog/labelled counts {len(catalog)}/{n_lab}")

    # ---------------- Analysis A
    led = pd.read_csv(P["test_ledger"])
    led["system_label"] = [LABEL[(s, v)] for s, v in zip(led.system, led.variant)]
    dec = d1_decompose(led, ["system_label"])
    a_cat, a_sys = d1_contrast(dec, "A0", [])
    summ = pd.read_csv(P["test_summary"])
    summ["system_label"] = [LABEL[(s, v)] for s, v in zip(summ.system, summ.variant)]
    a_sys = a_sys.merge(summ[["system_label", "L_fair_validation_plus_test"]], on="system_label")
    a_sys["matches_22_35J_L_fair"] = (a_sys.L_fair - a_sys.L_fair_validation_plus_test).abs() < 1e-9

    vcells = pd.read_csv(P["val_cells"])
    vcells["system_label"] = [LABEL[(s, v)] for s, v in zip(vcells.system, vcells.variant)]
    vdec = d1_decompose(vcells, ["cumulative_scope", "system_label"])
    va_cat, va_sys = d1_contrast(vdec, "A0", ["cumulative_scope"])

    # ---------------- Analysis B
    test_ev = load_slates("test")
    outs = [analysis_b("test", test_ev, freq, cats)]
    if not a.skip_validation:
        outs.append(analysis_b("validation_heldout", load_slates("validation"), freq, cats))
    b_sum, b_cat, b_cell, b_util, b_dedup = (pd.concat(x, ignore_index=True) for x in zip(*outs))

    key = ["split", "scheme", "n_min", "system_label"]
    f = b_sum[b_sum.dedup_rule == "first"].set_index(key)
    l = b_sum[b_sum.dedup_rule == "last"].set_index(key)
    sens = pd.DataFrame({"F_first": f.F, "F_last": l.F, "F_last_minus_first": l.F - f.F,
                         "coverage_first": f.category_coverage, "coverage_last": l.category_coverage,
                         "F_common_red_first_pct": f.F_common_reduction_vs_A0_pct,
                         "F_common_red_last_pct": l.F_common_reduction_vs_A0_pct}).reset_index()
    uf = b_util[b_util.dedup_rule == "first"].set_index(["split", "system_label"])
    ul = b_util[b_util.dedup_rule == "last"].set_index(["split", "system_label"])
    usens = pd.DataFrame({f"{m}_last_minus_first": ul[m] - uf[m] for m in ("Recall@10", "NDCG@10", "MRR@10")}).reset_index()

    # ---------------- write
    a.out.mkdir(parents=True)
    w = lambda df, name: df.to_csv(a.out / name, index=False)  # noqa: E731
    w(dec, "A_d1_identity_by_category_test.csv")
    w(a_cat, "A_d1_category_change_vs_A0_test.csv")
    w(a_sys, "A_d1_system_summary_test.csv")
    w(vdec, "A_d1_identity_by_category_validation_22_35F.csv")
    w(va_sys, "A_d1_system_summary_validation_22_35F.csv")
    w(b_sum, "B_F_summary.csv")
    w(b_cat, "B_category_level.csv")
    w(b_cell, "B_cell_level.csv")
    w(b_util, "B_utility.csv")
    w(b_dedup, "B_turn_dedup_audit.csv")
    w(sens, "B_dedup_sensitivity_F.csv")
    w(usens, "B_dedup_sensitivity_utility.csv")
    a0 = b_util[(b_util.split == "test") & (b_util.dedup_rule == "event_level") & (b_util.system_label == "A0")].iloc[0]
    checks = {
        "catalog_items_6924": len(catalog) == 6924, "labelled_items_568": n_lab == 568,
        "d1_identity_max_abs_residual_test": float(dec.abs_identity_residual.max()),
        "d1_identity_max_rel_residual_test": float(dec.rel_identity_residual.max()),
        "d1_recorded_vs_recomputed_max_abs_test": float(dec.abs_recorded_vs_recomputed.max()),
        "d1_identity_max_abs_residual_validation": float(vdec.abs_identity_residual.max()),
        "d1_recomputed_L_fair_matches_22_35J": bool(a_sys.matches_22_35J_L_fair.all()),
        "shapley_terms_sum_to_delta": bool(np.allclose(a_sys.shapley_total, a_sys.delta_L, atol=1e-12)),
        "event_level_A0_utility_reproduces_22_35J": bool(np.isclose(a0["Recall@10"], a0["orig_22_35_HR@10"])
                                                         and np.isclose(a0["NDCG@10"], a0["orig_22_35_NDCG@10"])
                                                         and np.isclose(a0["MRR@10"], a0["orig_22_35_MRR@10"])),
        "training_performed": False, "retrieval_performed": False, "reranking_performed": False,
        "parameter_search_performed": False, "validation_history_added_to_test_exposure": False,
    }
    manifest = {
        "experiment": "23.01_F1_read_only_rescoring_of_frozen_22_35_slates",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
        "git": git_info(), "script": Path(__file__).name, "script_sha256": sha256(Path(__file__)),
        "read_only_inputs_sha256": hashes,
        "schemes": {k: [x[0] for x in v] for k, v in SCHEMES.items()}, "n_min": list(NMIN),
        "systems": {lab: f"{s}/{v}" for s, v, lab in SYSTEMS},
        "turn_key": "(conv_id, source_record_index); one display unit per turn; ascending source_record_index",
        "dedup_rules": {"first": "list of the smallest event_id in the turn", "last": "largest event_id",
                        "event_level": "old 22.35 duplication (one list per (turn, target)), reference only"},
        "exposure_weight": "w(k) = 1/log2(1+k), k = 1..10; test-only, no validation history",
        "F_definition": "F(L) = mean over C_L+ of D_c = sum_{p in P_c} (e_cp - m_cp)^2 / m_cp; m_cp = M_cp / M_c",
        "theta_definition": "theta_c^min = min_{p in P_c} e_cp / m_cp",
        "gini_definition": "Gini of x_i over G_cp items (zeros included); undefined (NaN) when E_cp = 0",
        "utility_definition": "per (turn, target) pair against the turn's deduplicated list; Recall@10 = HR@10 (one target per pair)",
        "supplementary_split": None if a.skip_validation else "22.35F held-out validation (624 events), same metric",
        "validation_checks": checks,
        "outputs": sorted(p.name for p in a.out.iterdir()) + ["experiment_manifest.json"],
    }
    (a.out / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    # ---------------- console
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.6g}".format)
    print("CHECKS", json.dumps(checks, indent=1))
    print("\n[A] D1 system summary (test ledger)\n", a_sys.to_string(index=False))
    print("\n[A] per-category change vs A0 (A3-R0)\n", a_cat[a_cat.system_label == "A3-R0"].to_string(index=False))
    print("\n[A-val] 22.35F scopes\n", va_sys[["cumulative_scope", "system_label", "L_fair_A0", "L_fair", "L_fair_pct_change",
                                             "volume_share_of_delta_pct", "shape_share_of_delta_pct"]].to_string(index=False))
    print("\n[B] dedup audit\n", b_dedup.to_string(index=False))
    print("\n[B] utility\n", b_util.to_string(index=False))
    cols = ["split", "dedup_rule", "scheme", "n_min", "system_label", "C_plus", "C_L_plus", "category_coverage", "F",
            "common_categories", "F_common", "F_common_reduction_vs_A0_pct", "macro_theta_min", "worst_theta_min",
            "worst_theta_category", "categories_theta_min_zero", "supported_cells", "cells_zero_exposure",
            "macro_gini_within_cell"]
    print("\n[B] F summary\n", b_sum[cols].to_string(index=False))
    print("\n[B] dedup sensitivity F\n", sens.to_string(index=False))
    print("\n[B] dedup sensitivity utility\n", usens.to_string(index=False))
    print(f"\nOutput: {a.out}")


if __name__ == "__main__":
    main()
