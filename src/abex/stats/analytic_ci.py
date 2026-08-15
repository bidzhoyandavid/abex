"""Analytic confidence intervals matched to a specific test's own math.

`bootstrap_ci` is general-purpose but approximate: its percentile interval is
computed by an independent resampling procedure, so near the significance
boundary it can disagree with the test's own p-value (interval covers zero
while p < alpha, or vice versa). For t-test and z-test-proportions — where a
closed-form CI exists that inverts the same test statistic — that interval is
exact and can never disagree with the test's own decision.
"""

from __future__ import annotations

import pandas as pd
from scipy import stats as sps


def t_test_ci(
    control: pd.Series,
    treatment: pd.Series,
    alpha: float = 0.05,
    equal_var: bool = False,
) -> tuple[float, float]:
    """CI for `treatment.mean() - control.mean()`, inverting the same t-test.

    Parameters
    ----------
    control : pd.Series
        Control-group observations. Null values are dropped.
    treatment : pd.Series
        Treatment-group observations. Null values are dropped.
    alpha : float, default 0.05
        Two-sided significance level, must be in `(0, 1)`.
    equal_var : bool, default False
        Must match the `equal_var` used for the paired `t_test` call —
        Welch's or Student's t-test have different standard errors and
        degrees of freedom.

    Returns
    -------
    tuple[float, float]
        `(low, high)` bounds of the CI for the mean difference.

    Raises
    ------
    TypeError
        If `control`/`treatment` is not a pandas Series, or `equal_var` is
        not a bool.
    ValueError
        If `alpha` is not in `(0, 1)`, or either group has fewer than 2
        non-null observations.
    """
    if not isinstance(control, pd.Series):
        raise TypeError(f"control must be a pandas Series, got {type(control).__name__}")
    if not isinstance(treatment, pd.Series):
        raise TypeError(f"treatment must be a pandas Series, got {type(treatment).__name__}")
    if not isinstance(equal_var, bool):
        raise TypeError(f"equal_var must be a bool, got {type(equal_var).__name__}")
    if not (0 < alpha < 1):
        raise ValueError("alpha must be in (0, 1)")

    control, treatment = control.dropna(), treatment.dropna()
    n1, n2 = len(control), len(treatment)
    if n1 < 2 or n2 < 2:
        raise ValueError("each group needs at least 2 non-null observations")

    mean_diff = float(treatment.mean() - control.mean())
    var1, var2 = float(control.var(ddof=1)), float(treatment.var(ddof=1))

    if equal_var:
        pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
        se = (pooled_var * (1 / n1 + 1 / n2)) ** 0.5
        df = n1 + n2 - 2
    else:
        se1, se2 = var1 / n1, var2 / n2
        se = (se1 + se2) ** 0.5
        # Welch–Satterthwaite degrees of freedom — same as `scipy.stats.ttest_ind`
        # uses internally for `equal_var=False`.
        df = (se1 + se2) ** 2 / (se1**2 / (n1 - 1) + se2**2 / (n2 - 1))

    if se == 0:
        return mean_diff, mean_diff

    t_crit = float(sps.t.ppf(1 - alpha / 2, df))
    margin = t_crit * se
    return mean_diff - margin, mean_diff + margin


def proportions_ci(
    control: pd.Series,
    treatment: pd.Series,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Wald CI for `treatment_rate - control_rate`, inverting the same z-test.

    Parameters
    ----------
    control : pd.Series
        Control-group binary (0/1) observations. Null values are dropped.
    treatment : pd.Series
        Treatment-group binary (0/1) observations. Null values are dropped.
    alpha : float, default 0.05
        Two-sided significance level, must be in `(0, 1)`.

    Returns
    -------
    tuple[float, float]
        `(low, high)` bounds of the CI for the difference in proportions.

    Raises
    ------
    TypeError
        If `control`/`treatment` is not a pandas Series.
    ValueError
        If `alpha` is not in `(0, 1)`, or either group is empty after
        dropping nulls.
    """
    if not isinstance(control, pd.Series):
        raise TypeError(f"control must be a pandas Series, got {type(control).__name__}")
    if not isinstance(treatment, pd.Series):
        raise TypeError(f"treatment must be a pandas Series, got {type(treatment).__name__}")
    if not (0 < alpha < 1):
        raise ValueError("alpha must be in (0, 1)")

    control, treatment = control.dropna(), treatment.dropna()
    n1, n2 = len(control), len(treatment)
    if n1 == 0 or n2 == 0:
        raise ValueError("each group needs at least 1 non-null observation")

    p1, p2 = float(control.mean()), float(treatment.mean())
    diff = p2 - p1
    # Same pooled SE as `z_test_proportions` (not the unpooled textbook CI
    # formula): using a different SE than the test used to compute p-value
    # is exactly what makes a CI disagree with its own test at the boundary.
    p_pool = (control.sum() + treatment.sum()) / (n1 + n2)
    se = (p_pool * (1 - p_pool) * (1 / n1 + 1 / n2)) ** 0.5
    if se == 0:
        return diff, diff

    z_crit = float(sps.norm.ppf(1 - alpha / 2))
    margin = z_crit * se
    return diff - margin, diff + margin
