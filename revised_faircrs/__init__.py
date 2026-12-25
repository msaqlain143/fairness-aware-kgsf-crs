"""Revised KG-FairCRS (Section 3, 23.x line): intrinsic-merit, turn-level, test-only estimand.

Modules
-------
groups    fixed popularity schemes, intrinsic merit M_{c,p} = |G_{c,p}|, P_c, C+
metrics   D_c / F(L), coverage, theta_c^min, within-cell Gini, common-set reduction, utility
data      validation-only loading, 60/20/20 conversation split (seed 2200), turn deduplication
rerank    C1-C3 list construction, deficit controllers (Form 1/2), FairCo, per-list calibration
bootstrap paired conversation-cluster bootstrap

Nothing in this package reads the independent-test split.
"""
from . import groups, metrics, rerank  # noqa: F401
