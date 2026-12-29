"""23.11 helpers: trade-off curves and Relative shortfall against Cat-FairCo (additive module).

Implements docs/PROTOCOL_23_10_to_23_12.md, Section 13.1 as changed by Section 15 (Amendment 1).
Folds, selection, placebos and the bootstrap come unchanged from ablation_2310.
"""
from __future__ import annotations

import copy
import warnings

import numpy as np

from . import ablation_2310 as A, heldout_2308 as H, rerank
from .diagnostics_2306 import _norm, xquad_list
from .metrics import K, W

GAMMAS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
RS, RSKG, CF, CFKG, CFSH = ("Relative shortfall", "Relative shortfall + KG", "Cat-FairCo", "Cat-FairCo + KG", "Cat-FairCo + KG-shuffled")
GF, XC, XP, BB = "Global-FairCo", "xQuAD-Cat", "xQuAD-Pop", "Backbone"
SYSTEMS = (RS, RSKG, CF, CFKG, GF, XC, XP)
SAVED_NAME = {BB: "Backbone", RS: "NoKG", RSKG: "KG", CF: "Cat-FairCo", CFKG: "Cat-FairCo+KG"}  # names in 23.10
LEVEL_LAYOUT = (GF, XP)     # methods whose correction depends on the popularity level only


# ----------------------------------------------------------------------------- pools and lists
def reduce_pool_levels(t, level, k: int = K):
    """The k best-ranked candidates of each popularity level.

    For Global-FairCo and xQuAD-Pop all candidates of one level always share the same correction, so
    they are displayed in backbone order and only the first k of a level can appear in the list.
    """
    lv = level[t.rows]
    keep = np.sort(np.concatenate([np.flatnonzero(lv == p)[:k] for p in (0, 1, 2)]))
    r = copy.copy(t)
    r.ids, r.rows, r.score, r.kappa, r.kg_rank = (a[keep] for a in (t.ids, t.rows, t.score, t.kappa, t.kg_rank))
    r.q = {key: v[keep] for key, v in t.q.items()}
    r.sn = t.sn[keep]
    return r


def prepare(t, S, G):
    """(cell-level pool, level-only pool); t.sn is the min-max score over the FULL pool (xQuAD)."""
    t = copy.copy(t)
    t.sn = _norm(t.score, "minmax")
    r = A.reduce_pool(t, S)
    keep = np.isin(t.ids, r.ids)
    r.sn = t.sn[keep]
    return r, reduce_pool_levels(t, G.level)


def xquad_run(turns, S, G, variant: str, gamma: float):
    """xQuAD-Cat (aspects = cells of categories present) or xQuAD-Pop (three levels), as in 23.08."""
    lists, rows = [], []
    for t in turns:
        if variant == XP:
            M, P = G.B[t.rows], G.m
        else:
            M = S.B[t.rows]
            present = np.unique(S.cell_cat[M.sum(axis=0) > 0])
            P = np.where(np.isin(S.cell_cat, present), S.m / max(len(present), 1), 0.0)
        pos = xquad_list(t.sn, M, P, gamma)
        lists.append(t.ids[pos])
        rows.append(t.rows[pos])
    return rerank.RunResult(lists, rows, np.zeros(len(lists)), np.zeros(len(lists)))


def grid(system: str, cfg: dict) -> list:
    """[(omega, strength)], strength = lambda or gamma."""
    if system == BB:
        return [(1.0, 0.0)]
    if system in (XC, XP):
        return [(1.0, g) for g in cfg["gammas"]]
    return [(o, l) for o in (cfg["omegas"] if "KG" in system else (1.0,)) for l in cfg["lams"]]


def run_system(system: str, turns, S, G, omega: float, strength: float):
    if system in (XC, XP):
        return xquad_run(turns, S, G, system, strength)
    if system == GF:
        return rerank.run_sequence(turns, rerank.FairCoController(G, strength, "Vc"), 0.0)
    return A.run_lists(turns, S, "fairco" if system.startswith("Cat") else "ratio", omega, strength)


# ----------------------------------------------------------------------------- labels (Section 15.3)
def label(effect, lo, hi, margin, lower_is_better: bool, at_floor: bool = False) -> str:
    """At floor -> Better/Worse -> Equivalent -> Unresolved, for X relative to Y."""
    if at_floor:
        return "At floor"
    if (lo > 0 or hi < 0) and abs(effect) >= margin:
        return "Better" if (effect < 0) == lower_is_better else "Worse"
    return "Equivalent" if -margin < lo and hi < margin else "Unresolved"


def add_labels(r: dict) -> dict:
    """Labels for F and Recall@10 of one group_contrast row."""
    r["label_F"] = label(r["d_F_n5"], r["d_F_n5_lo"], r["d_F_n5_hi"], A.F_MARGIN, True,
                         r["F_x_n5"] < A.F_MARGIN and r["F_y_n5"] < A.F_MARGIN)
    r["label_Recall"] = label(r["d_Recall@10"], r["d_Recall@10_lo"], r["d_Recall@10_hi"], A.RECALL_MARGIN, False)
    return r


# ----------------------------------------------------------------------------- theta (Section 15.4)
def smallest_cells(S) -> np.ndarray:
    """Index of the smallest-merit cell of every comparable category."""
    return np.array([min(np.flatnonzero(S.cell_cat == c), key=lambda k: S.M[k]) for c in range(len(S.categories))])


def theta_cells(E, S) -> np.ndarray:
    """theta per [replicate x cell]; NaN where the category has no exposure."""
    tot = np.stack([E[:, S.cell_cat == c].sum(axis=1) for c in range(len(S.categories))], axis=1)[:, S.cell_cat]
    return np.divide(E, tot, out=np.full(E.shape, np.nan), where=tot > 0) / S.m


def theta_metrics(E, S, shared) -> dict:
    """All theta outcomes of Section 15.4 on the shared categories (mask [reps x categories])."""
    lev = np.array([p for _, p in S.cells])
    th = np.where(shared[:, S.cell_cat], theta_cells(E, S), np.nan)
    per_c = np.stack([np.min(th[:, S.cell_cat == c], axis=1) for c in range(len(S.categories))], axis=1)
    sm = smallest_cells(S)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = {"mean_theta_min": np.nanmean(per_c, axis=1), "worst_theta_min": np.nanmin(per_c, axis=1),
               "theta_smallest_cell": np.nanmean(th[:, sm], axis=1)}
        for p in np.unique(lev[sm]):
            out[f"theta_smallest_cell_L{p + 1}"] = np.nanmean(th[:, sm[lev[sm] == p]], axis=1)
        for p in range(3):
            c = th[:, lev == p]
            out[f"theta_L{p + 1}"] = np.nanmean(c, axis=1)
            out[f"shortfall_L{p + 1}"] = np.nanmean(np.where(np.isnan(c), np.nan, np.maximum(0.0, 1.0 - c)), axis=1)
    return out


class TradeoffBootstrap(A.GroupBootstrap):
    """GroupBootstrap (same draws) plus paired theta contrasts."""

    def theta_contrast(self, x: str, y: str) -> list:
        S, M = self.S_list[0], {}
        for mode in ("point", "boot"):
            Ex, Ey = (self.counts[mode] @ self.aggs[k][0][0] for k in (x, y))
            sh = self._stats(x, mode)[1][0][2] & self._stats(y, mode)[1][0][2]
            M[mode] = theta_metrics(Ex, S, sh), theta_metrics(Ey, S, sh)
        rows = []
        for m, vx in M["point"][0].items():
            d = M["boot"][0][m] - M["boot"][1][m]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            rows.append({"metric": m, "x": vx[0], "y": M["point"][1][m][0], "difference": vx[0] - M["point"][1][m][0], "lo": lo, "hi": hi})
        return rows


# ----------------------------------------------------------------------------- replacement (Section 15.7)
def swap_steps(base, final, labelled) -> tuple:
    """Lists after (1) labelled-for-labelled swaps and (2) all swaps in place, and swap counts.

    base, final: catalog rows in display order. Entering and leaving movies are paired in rank order,
    labelled with labelled first. Step 2 holds exactly the movies of `final`, in the slots of `base`.
    """
    bs, fs = set(map(int, base)), set(map(int, final))
    out, inn = [i for i, m in enumerate(base) if int(m) not in fs], [int(m) for m in final if int(m) not in bs]
    oL, iL = [i for i in out if labelled[base[i]]], [m for m in inn if labelled[m]]
    n = min(len(oL), len(iL))
    s1 = np.array(base).copy()
    for i, m in zip(oL[:n], iL[:n]):
        s1[i] = m
    s2, used_i, used_m = s1.copy(), set(oL[:n]), set(iL[:n])
    cnt = {"L_for_L": n, "L_for_U": 0, "U_for_L": 0, "U_for_U": 0}
    for i, m in zip([i for i in out if i not in used_i], [m for m in inn if m not in used_m]):
        s2[i] = m
        cnt[f"{'L' if labelled[m] else 'U'}_for_{'L' if labelled[base[i]] else 'U'}"] += 1
    return s1, s2, cnt


def replacement(base_rows, final_rows, S) -> dict:
    """Split the reduction of F from the backbone into the three steps; common exposed categories."""
    lab = A.comparable(S, np.arange(len(S.catalog)))
    E, tot = np.zeros((4, S.n_cells)), {}
    for b, f in zip(base_rows, final_rows):
        s1, s2, c = swap_steps(b, f, lab)
        for i, l in enumerate((b, s1, s2, f)):
            E[i] += W @ S.B[l]
        for k, v in c.items():
            tot[k] = tot.get(k, 0) + v
    D, _, inC = H._cat_terms(E, S)
    sh = inC.all(axis=0)
    F = D[:, sh].mean(axis=1)
    gain = F[0] - F[3]
    share = lambda x: x / gain if abs(gain) > 1e-9 else np.nan
    lb, lf = (float(np.mean([lab[r].sum() for r in R])) for R in (base_rows, final_rows))
    return {"shared_categories": int(sh.sum()), "F_backbone": F[0], "F_step1_L_for_L": F[1], "F_step2_all_swaps": F[2], "F_final_order": F[3],
            "reduction": gain, "share_L_for_L": share(F[0] - F[1]), "share_unlabelled_replaced": share(F[1] - F[2]), "share_order": share(F[2] - F[3]),
            "labelled_per_list_backbone": lb, "labelled_per_list_final": lf, **{f"swaps_{k}": v for k, v in tot.items()}}


# ----------------------------------------------------------------------------- figure
STYLE = {RS: ("#1b64be", "-", "o"), RSKG: ("#1b64be", "--", "o"), CF: ("#e76624", "-", "s"), CFKG: ("#e76624", "--", "s"),
         GF: ("#00b894", "-", "^"), XC: ("#8a2f6b", "-", "D"), XP: ("#f2a600", "-", "v")}


def pareto(ret, F, ok):
    """Pareto-optimal feasible points, ascending retention (the points used by interpolate_curve)."""
    best, out = np.inf, []
    for x, f in sorted(((x, f) for x, f, o in zip(ret, F, ok) if o), reverse=True):
        if f < best:
            best = f
            if out and out[-1][0] == x:
                out[-1] = (x, f)
            else:
                out.append((x, f))
    return np.array(out[::-1]).reshape(-1, 2)


def plot_tradeoff(settings, selected, path, panels, xlim=(0.93, 1.012)):
    """One panel per (backbone, turns): pooled curves, selected points (r = .97 filled) and reduced coverage."""
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.size": 7.5, "axes.linewidth": 0.6})
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(len(panels), 1, figsize=(3.4, 2.05 * len(panels) + 1.0), sharex=True)
    for ax, (b, sub, title) in zip(np.atleast_1d(axes), panels):
        P, Q = settings[(settings.backbone == b) & (settings.turns == sub)], selected[(selected.backbone == b) & (selected.turns == sub)]
        for s, (col, ls, mk) in STYLE.items():
            p = P[P.system == s]
            c = pareto(p["Recall@10_retention"], p.F_n5, p.coverage_ok)
            if len(c):
                ax.plot(c[:, 0], c[:, 1], ls=ls, color=col, lw=1.2, zorder=2)
            low = p[~p.coverage_ok & p["Recall@10_retention"].between(*xlim)]
            ax.plot(low["Recall@10_retention"], low.F_n5, "x", color=col, ms=3, mew=0.7, alpha=0.8, zorder=1)
            q = Q[Q.system == s]
            for r in q.itertuples():
                main = r.r == 0.97
                ax.plot(r.retention, r.F_n5, mk, color=col, mfc=col if main and ls == "-" else "white", ms=5.5 if main else 3.2,
                        mew=0.9, zorder=4 if main else 3)
        ax.plot(1, P[P.system == BB].F_n5.iloc[0], "*", color="black", ms=7, zorder=5)
        ax.axhline(A.F_MARGIN, color="0.55", lw=0.6, ls=":")
        ax.set_yscale("log"); ax.set_xlim(*xlim); ax.set_ylabel("$F$ (log scale, lower is fairer)")
        ax.set_title(title, fontsize=8, loc="left"); ax.grid(color="0.92", lw=0.5); ax.set_axisbelow(True)
        for e in ("top", "right"):
            ax.spines[e].set_visible(False)
    np.atleast_1d(axes)[-1].set_xlabel("Realised Recall@10 retention")
    h = [Line2D([], [], color=c, ls=l, marker=m, ms=4.5, mfc=c if l == "-" else "white", lw=1.2, label=s) for s, (c, l, m) in STYLE.items()]
    h += [Line2D([], [], color="black", marker="*", ls="", ms=6, label=BB), Line2D([], [], color="0.4", marker="x", ls="", ms=4, label="Coverage below backbone"),
          Line2D([], [], color="0.55", ls=":", lw=0.8, label="$F$ margin (0.15)")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=6.8)
    fig.tight_layout(rect=(0, 0.98 / fig.get_figheight(), 1, 1))
    fig.savefig(path)
    plt.close(fig)
