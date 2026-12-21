"""Effect by segment and a test for whether segments differ.

A segment breakdown answers two separate questions, and mixing them up is the
classic mistake: "is there an effect inside this segment?" (one test per
segment, so the p-values need a multiple-testing correction) and "does the
effect differ between segments?" (one heterogeneity test across all of them).
A segment that is significant while another is not does not mean the segments
differ — only the heterogeneity test speaks to that.

Each per-segment test uses the same math as the overall test (`t_test` /
`z_test_proportions`), and its CI inverts that same test, so a segment's CI and
p-value never disagree. Ratio metrics are handled by the caller: linearize
them first (`abex.stats.ratio.linearize_groups`) and pass the linearized values
with `method="t_test"`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats as sps

from abex.stats.analytic_ci import proportions_ci, t_test_ci
from abex.stats.frequentist import t_test, z_test_proportions_from_series
from abex.stats.multiple_testing import benjamini_hochberg, bonferroni

Method = Literal["t_test", "z_proportions"]
Correction = Literal["bh", "bonferroni"]


@dataclass
class SegmentEffect:
    segment: object
    n_control: int
    n_treatment: int
    control_mean: float
    treatment_mean: float
    absolute_diff: float
    relative_lift: float
    ci_low: float
    ci_high: float
    p_value: float
    p_adjusted: float
    significant: bool


@dataclass
class SegmentReport:
    method: str
    correction: str
    alpha: float
    segments: list[SegmentEffect]
    # Segments with fewer than `min_units` per group: reported, not tested.
    skipped: list[object] = field(default_factory=list)
    # Rows without a segment value are left out of every segment.
    dropped_rows: int = 0
    # Cochran's Q across tested segments; nan when fewer than two have a usable SE.
    heterogeneity_q: float = float("nan")
    heterogeneity_p: float = float("nan")


def _standard_error(control: pd.Series, treatment: pd.Series, method: Method) -> float:
    """SE of the difference — the same one the per-segment test uses."""
    n1, n2 = len(control), len(treatment)
    if method == "z_proportions":
        pooled = (control.sum() + treatment.sum()) / (n1 + n2)
        return float((pooled * (1 - pooled) * (1 / n1 + 1 / n2)) ** 0.5)
    return float((control.var(ddof=1) / n1 + treatment.var(ddof=1) / n2) ** 0.5)


def _cochran_q(diffs: list[float], errors: list[float]) -> tuple[float, float]:
    usable = [(d, se) for d, se in zip(diffs, errors) if se > 0 and np.isfinite(se)]
    if len(usable) < 2:
        return float("nan"), float("nan")
    weights = np.array([1 / se**2 for _, se in usable])
    values = np.array([d for d, _ in usable])
    pooled = float(np.sum(weights * values) / np.sum(weights))
    q = float(np.sum(weights * (values - pooled) ** 2))
    return q, float(sps.chi2.sf(q, len(usable) - 1))


def segment_effects(
    data: pd.DataFrame,
    *,
    value: str,
    group: str,
    segment: str,
    control: object,
    treatment: object,
    method: Method = "t_test",
    alpha: float = 0.05,
    correction: Correction = "bh",
    min_units: int = 2,
) -> SegmentReport:
    """Treatment-vs-control effect inside each segment, corrected for multiplicity.

    Parameters
    ----------
    data : pd.DataFrame
        One row per unit.
    value : str
        Column with the metric value (0/1 for `method="z_proportions"`).
    group : str
        Column with the group label.
    segment : str
        Column to split by.
    control, treatment : object
        Group labels to compare.
    method : {"t_test", "z_proportions"}, default "t_test"
        Welch's t-test or the pooled z-test for proportions, with matching CI.
    alpha : float, default 0.05
        Two-sided significance level for CIs and for the corrected decision.
    correction : {"bh", "bonferroni"}, default "bh"
        Correction across the tested segments.
    min_units : int, default 2
        Minimum non-null units per group for a segment to be tested.

    Returns
    -------
    SegmentReport
        Per-segment effects in segment order, skipped segments, dropped rows,
        and the heterogeneity test.

    Raises
    ------
    TypeError
        If `data` is not a DataFrame.
    ValueError
        If a column is missing, `method`/`correction` is unknown, `alpha` is not
        in `(0, 1)`, or `min_units` is below 2.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"data must be a pandas DataFrame, got {type(data).__name__}")
    for name in (value, group, segment):
        if name not in data.columns:
            raise ValueError(f"column {name!r} not found")
    if method not in ("t_test", "z_proportions"):
        raise ValueError(f"unknown method {method!r}")
    if correction not in ("bh", "bonferroni"):
        raise ValueError(f"unknown correction {correction!r}")
    if not (0 < alpha < 1):
        raise ValueError("alpha must be in (0, 1)")
    if min_units < 2:
        raise ValueError("min_units must be at least 2")

    rows = data[[value, group, segment]]
    has_segment = rows[segment].notna()
    dropped = int((~has_segment).sum())
    rows = rows[has_segment & rows[value].notna()]

    tested: list[tuple[object, pd.Series, pd.Series]] = []
    skipped: list[object] = []
    for name in sorted(rows[segment].unique(), key=str):
        inside = rows[rows[segment] == name]
        first = inside.loc[inside[group] == control, value].astype(float)
        second = inside.loc[inside[group] == treatment, value].astype(float)
        if len(first) < min_units or len(second) < min_units:
            skipped.append(name)
        else:
            tested.append((name, first, second))

    report = SegmentReport(
        method=method,
        correction=correction,
        alpha=alpha,
        segments=[],
        skipped=skipped,
        dropped_rows=dropped,
    )
    if not tested:
        return report

    raw: list[tuple[float, tuple[float, float]]] = []
    for _, first, second in tested:
        if method == "z_proportions":
            result = z_test_proportions_from_series(first, second)
            interval = proportions_ci(first, second, alpha=alpha)
        else:
            result = t_test(first, second)
            interval = t_test_ci(first, second, alpha=alpha)
        # Zero variance in both groups gives a nan p-value: there is nothing to detect.
        p_value = 1.0 if np.isnan(result.p_value) else float(result.p_value)
        raw.append((p_value, interval))

    adjust = benjamini_hochberg if correction == "bh" else bonferroni
    corrected = adjust([p for p, _ in raw], alpha=alpha)

    diffs: list[float] = []
    errors: list[float] = []
    for (name, first, second), (p_value, (low, high)), adjusted, reject in zip(
        tested, raw, corrected.adjusted_p_values, corrected.reject
    ):
        control_mean, treatment_mean = float(first.mean()), float(second.mean())
        diff = treatment_mean - control_mean
        report.segments.append(
            SegmentEffect(
                segment=name,
                n_control=len(first),
                n_treatment=len(second),
                control_mean=control_mean,
                treatment_mean=treatment_mean,
                absolute_diff=diff,
                relative_lift=float("nan") if control_mean == 0 else diff / control_mean,
                ci_low=float(low),
                ci_high=float(high),
                p_value=p_value,
                p_adjusted=float(adjusted),
                significant=bool(reject),
            )
        )
        diffs.append(diff)
        errors.append(_standard_error(first, second, method))

    report.heterogeneity_q, report.heterogeneity_p = _cochran_q(diffs, errors)
    return report
