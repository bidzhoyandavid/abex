"""Point estimate and interval that match the Mann-Whitney test.

A rank test does not compare means, so a mean-difference interval placed next
to its p-value describes a different quantity: on a skewed metric the p-value
can be firmly significant while the mean interval covers zero, and the table
then looks self-contradictory when in fact it is comparing two things.

What Mann-Whitney does estimate is the Hodges-Lehmann shift — the median of
every treatment-minus-control pair. Its interval is built by inverting the
test, so it covers zero exactly when the test fails to reject.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

# All pairwise differences at once, while that stays affordable in memory:
# above this the pairs are sampled instead. 20M is ~160MB as float64.
EXACT_PAIR_LIMIT = 20_000_000
SAMPLED_PAIRS = 3_000_000

# Below this the normal approximation to the rank distribution is not worth
# trusting, and no interval is better than a wrong one.
MIN_GROUP = 5


@dataclass(frozen=True)
class ShiftEstimate:
    """Hodges-Lehmann shift with the interval that inverts Mann-Whitney."""

    shift: float
    ci_low: float | None
    ci_high: float | None
    sampled: bool


def _pairwise_differences(
    control: np.ndarray, treatment: np.ndarray, random_state: int
) -> tuple[np.ndarray, bool]:
    """`treatment - control` over every pair, or a random sample of them."""
    total = len(control) * len(treatment)
    if total <= EXACT_PAIR_LIMIT:
        return (treatment[:, None] - control[None, :]).ravel(), False
    rng = np.random.default_rng(random_state)
    i = rng.integers(0, len(treatment), SAMPLED_PAIRS)
    j = rng.integers(0, len(control), SAMPLED_PAIRS)
    return treatment[i] - control[j], True


def hodges_lehmann_shift(
    control: pd.Series,
    treatment: pd.Series,
    alpha: float = 0.05,
    random_state: int = 0,
) -> ShiftEstimate:
    """Median pairwise difference, with the Mann-Whitney interval around it.

    Parameters
    ----------
    control : pd.Series
        Control-group observations. Null values are dropped.
    treatment : pd.Series
        Treatment-group observations. Null values are dropped.
    alpha : float, default 0.05
        Two-sided significance level, must be in `(0, 1)`.
    random_state : int, default 0
        Seed used only when the pair set is too large to build exactly.

    Returns
    -------
    ShiftEstimate
        The `shift` estimate, its bounds, and whether the pairs were sampled.
        Bounds are `None` when either group is too small for the normal
        approximation the interval rests on.

    Raises
    ------
    TypeError
        If `control`/`treatment` is not a pandas Series, or `alpha` is not a
        number.
    ValueError
        If either group has no non-null observations, or `alpha` is not in
        `(0, 1)`.
    """
    for name, values in (("control", control), ("treatment", treatment)):
        if not isinstance(values, pd.Series):
            raise TypeError(f"{name} must be a pandas Series, got {type(values).__name__}")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool):
        raise TypeError(f"alpha must be a number, got {type(alpha).__name__}")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")

    control_arr = control.dropna().to_numpy(dtype=float)
    treatment_arr = treatment.dropna().to_numpy(dtype=float)
    for name, arr in (("control", control_arr), ("treatment", treatment_arr)):
        if len(arr) == 0:
            raise ValueError(f"{name} has no non-null observations")

    differences, sampled = _pairwise_differences(control_arr, treatment_arr, random_state)
    shift = float(np.median(differences))

    n_c, n_t = len(control_arr), len(treatment_arr)
    if min(n_c, n_t) < MIN_GROUP:
        return ShiftEstimate(shift=shift, ci_low=None, ci_high=None, sampled=sampled)

    # The bound is the k-th smallest of the n_c * n_t differences, where k
    # comes from the null distribution of the rank sum. Taken by rank share so
    # a sampled pair set lands in the same place as the full one would.
    total_pairs = n_c * n_t
    z = float(norm.ppf(1 - alpha / 2))
    k = total_pairs / 2 - z * np.sqrt(n_c * n_t * (n_c + n_t + 1) / 12)
    if k < 1:
        return ShiftEstimate(shift=shift, ci_low=None, ci_high=None, sampled=sampled)

    ordered = np.sort(differences)
    share = (k - 1) / total_pairs
    low_index = min(int(share * len(ordered)), len(ordered) - 1)
    return ShiftEstimate(
        shift=shift,
        ci_low=float(ordered[low_index]),
        ci_high=float(ordered[len(ordered) - 1 - low_index]),
        sampled=sampled,
    )
