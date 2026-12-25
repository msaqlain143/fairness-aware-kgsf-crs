"""Shared harness for the 23.02-23.04 validation-only experiments.

Every system is evaluated with the same protocol:
  * turns of the evaluated split only, in ascending source_record_index order (sigma);
  * reported F(L) uses exposure from the evaluated split's turns only (never warm/tune history);
  * controller ledger "zero": empty at the start of the evaluated split;
    "warm": the same controller first serves every earlier validation split in protocol order
    (tune: warm; held-out: warm then tune). Prefix lists are never scored.
  * utility over (turn, target) pairs; retention is relative to A0 on the same split.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import bootstrap, data, groups, metrics, rerank

ROOT = data.ROOT
PRIMARY, SECONDARY = 5, 3   # S3 n_min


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


class Context:
    """Catalog, structures and validation turns, loaded once."""

    def __init__(self):
        catalog, freq, cats = groups.load_catalog(data.PATHS["catalog"], data.PATHS["profiles"])
        self.catalog, self.freq, self.cats = catalog, freq, cats
        self.S = groups.build_structure(catalog, freq, cats, "S3", PRIMARY)
        self.S3 = groups.build_structure(catalog, freq, cats, "S3", SECONDARY)
        self.G = groups.build_global_structure(catalog, freq, "S3")
        if (len(self.S.categories), self.S.n_cells, len(self.S3.categories), self.S3.n_cells) != (14, 36, 20, 48):
            raise ValueError("locked S3 structure counts changed")
        self.turns = data.load_validation_turns(self.S.row_of)
        self.split = {s: [t for t in self.turns if t.split == s] for s in ("warm", "tune", "heldout")}
        self.base = {}
        for s in ("tune", "heldout"):
            res = rerank.run_sequence(self.split[s], rerank.Baseline(), 0.0)
            self.base[s] = self.evaluate(s, res)
            self.base[s]["_lists"] = res.lists

    def prefix(self, split, init):
        if init == "zero":
            return []
        return self.split["warm"] if split == "tune" else self.split["warm"] + self.split["tune"]

    def evaluate(self, split, res, base=None):
        turns = self.split[split]
        x = metrics.item_exposure(res.lists, self.S.row_of, len(self.catalog))
        out = {"split": split, "turns": len(turns), "pairs": sum(len(t.targets) for t in turns)}
        for tag, S in (("n5", self.S), ("n3", self.S3)):
            bt = base[f"terms_{tag}"] if base is not None else None
            r = metrics.evaluate_fairness(x, S, bt)
            out[f"terms_{tag}"] = r.pop("terms")
            out.update({f"{k}_{tag}": v for k, v in r.items()})
        h = n = rr = 0.0
        for t, lst in zip(turns, res.lists):
            for tgt in t.targets:
                a, b, c = metrics.pair_utility(lst, tgt)
                h, n, rr = h + a, n + b, rr + c
        P = out["pairs"]
        out.update({"Recall@10": h / P, "NDCG@10": n / P, "MRR@10": rr / P,
                    "mean_eligible": float(res.n_eligible.mean()),
                    "fallback_turn_rate": float((res.fallback > 0).mean()),
                    "mean_fallback_slots": float(res.fallback.mean())})
        if base is not None:
            out["recall_retention"] = out["Recall@10"] / base["Recall@10"]
            out["ndcg_retention"] = out["NDCG@10"] / base["NDCG@10"]
            out["mrr_retention"] = out["MRR@10"] / base["MRR@10"]
        return out

    def run(self, split, controller_factory, tau_q, qkey="R0", init="zero", calibrate=None):
        ctl = controller_factory() if controller_factory is not None else None
        res = rerank.run_sequence(self.split[split], ctl, tau_q, qkey, self.prefix(split, init), calibrate)
        ev = self.evaluate(split, res, self.base[split])
        ev["_lists"] = res.lists
        return ev

    def run_fixed_lists(self, split, lists_by_sid):
        """Rescore frozen external slates (one list per turn) under the same protocol."""
        lists = [np.asarray(lists_by_sid[t.sid]) for t in self.split[split]]
        res = rerank.RunResult(lists, [], np.full(len(lists), np.nan), np.zeros(len(lists)))
        ev = self.evaluate(split, res, self.base[split])
        ev["_lists"] = lists
        return ev

    def bootstrap(self, split, systems: dict, reps=2000, seed=2302):
        turns = self.split[split]
        aggs = {}
        for name, lists in systems.items():
            _, E, U = bootstrap.conversation_aggregates(turns, lists, [self.S, self.S3])
            aggs[name] = (E, U)
        return bootstrap.paired_bootstrap(aggs, "A0", [self.S, self.S3], reps, seed)


REPORT_COLS = ["Recall@10", "NDCG@10", "MRR@10", "recall_retention", "ndcg_retention",
               "F_n5", "reduction_pct_n5", "coverage_n5", "C_L_plus_n5", "mean_theta_min_n5", "worst_theta_min_n5",
               "zero_exposure_cells_n5", "mean_gini_n5",
               "F_n3", "reduction_pct_n3", "coverage_n3", "mean_theta_min_n3", "zero_exposure_cells_n3", "mean_gini_n3",
               "mean_eligible", "fallback_turn_rate", "mean_fallback_slots"]


def flat(ev: dict) -> dict:
    return {k: v for k, v in ev.items() if not k.startswith("_") and not k.startswith("terms_")}


def select(df: pd.DataFrame, retention: float, min_coverage: float | None = None):
    """Feasible: Recall@10 and NDCG@10 retention >= retention on tune and, optionally, category
    coverage (S3, n_min=5) >= min_coverage (the coverage non-degradation guard, i.e. A0's tune
    coverage). Best: max common-set reduction (S3, n_min=5); ties go to higher NDCG@10, then
    smaller lambda."""
    feas = df[(df.recall_retention >= retention - 1e-12) & (df.ndcg_retention >= retention - 1e-12)]
    if min_coverage is not None:
        feas = feas[feas.coverage_n5 >= min_coverage - 1e-12]
    if feas.empty:
        return None
    sort_cols = ["reduction_pct_n5", "NDCG@10"] + (["lam"] if "lam" in df else [])
    asc = [False, False] + ([True] if "lam" in df else [])
    return feas.sort_values(sort_cols, ascending=asc).iloc[0]


def bootstrap_table(ci: dict, evs: dict) -> pd.DataFrame:
    rows = []
    for name, res in ci.items():
        ev = evs[name]
        row = {"system": name}
        for m in ("Recall@10", "NDCG@10", "MRR@10"):
            row[m] = ev[m]
            row[f"{m}_ci"] = f"[{res[m][0]:.4f}, {res[m][1]:.4f}]"
            row[f"d_{m}_ci"] = f"[{res['d_' + m][0]:+.4f}, {res['d_' + m][1]:+.4f}]"
        for tag in ("n5", "n3"):
            row[f"F_{tag}"] = ev[f"F_{tag}"]
            row[f"F_{tag}_ci"] = f"[{res[f'F_S3_{tag}'][0]:.3f}, {res[f'F_S3_{tag}'][1]:.3f}]"
            row[f"reduction_pct_{tag}"] = ev.get(f"reduction_pct_{tag}", 0.0 if name == "A0" else float("nan"))
            lo, hi = res[f"reduction_pct_S3_{tag}"]
            row[f"reduction_pct_{tag}_ci"] = f"[{lo:.1f}, {hi:.1f}]"
        rows.append(row)
    return pd.DataFrame(rows)


def input_hashes():
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in data.PATHS.values()}


def write_manifest(out: Path, experiment: str, script: Path, extra: dict):
    m = {"experiment": experiment, "created_utc": datetime.now(timezone.utc).isoformat(),
         "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
         "git": git_info(), "script": script.name, "script_sha256": sha256(script),
         "library_sha256": {p.name: sha256(p) for p in sorted((ROOT / "revised_faircrs").glob("*.py"))},
         "read_only_inputs_sha256": input_hashes(),
         "test_split_accessed": False, "training_performed": False, "retrieval_performed": False,
         **extra, "outputs": sorted(p.name for p in out.iterdir()) + ["experiment_manifest.json"]}
    (out / "experiment_manifest.json").write_text(json.dumps(m, indent=2, default=str), encoding="utf-8")
    return m
