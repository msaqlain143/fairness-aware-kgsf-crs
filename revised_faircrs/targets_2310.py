"""23.10+ duplicate-target helper (additive; no existing module is modified).

Protocol 23.10-23.12, Section 2 (utility): Y_tau is the *set* of target items of turn tau, so a
movie listed twice in one turn counts once. The loaders keep one entry per event, which counts it
twice. Old scripts do not import this module and therefore still reproduce.
"""
from __future__ import annotations

import copy


def dedupe_targets(turns: list) -> list:
    """Return copies of the turns with Y_tau as distinct targets, in first-seen order.

    The input turns are not modified. Every other attribute (pool, scores, kappa, kg_rank,
    event_ids) is shared with the original turn.
    """
    out = []
    for t in turns:
        c = copy.copy(t)
        c.targets = list(dict.fromkeys(int(v) for v in t.targets))
        out.append(c)
    return out


def target_counts(turns: list) -> dict:
    """Turn-target pair counts under both rules, for reporting the old count next to the new one."""
    listed = sum(len(t.targets) for t in turns)
    distinct = sum(len({int(v) for v in t.targets}) for t in turns)
    affected = sum(len({int(v) for v in t.targets}) < len(t.targets) for t in turns)
    return {"turns": len(turns), "pairs_listed": listed, "pairs_distinct": distinct,
            "repeated_pairs": listed - distinct, "turns_with_repeats": affected}
