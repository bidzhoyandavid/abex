"""Bootstrap CI and permutation tests — distribution-free, robust to skew
and outliers at the cost of compute.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class BootstrapResult:
    point_estimate: float
    ci_low: float
    ci_high: float
    alpha: float
    n_resamples: int
    random_state: int


def _check_series(name: str, values: pd.Series) -> None:
    if not isinstance(values, pd.Series):
        raise TypeError(f"{name} must be a pandas Series, got {type(values).__name__}")


def _check_common_args(alpha: float, n_iterations: int, n_iterations_name: str, random_state: int) -> None:
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool):
        raise TypeError(f"alpha must be a number, got {type(alpha).__name__}")
    if not (0 < alpha < 1):
        raise ValueError("alpha must be in (0, 1)")
    if not isinstance(n_iterations, int) or isinstance(n_iterations, bool):
        raise TypeError(f"{n_iterations_name} must be an int, got {type(n_iterations).__name__}")
    if n_iterations <= 0:
        raise ValueError(f"{n_iterations_name} must be positive")
    if not isinstance(random_state, int) or isinstance(random_state, bool):
        raise TypeError(f"random_state must be an int, got {type(random_state).__name__}")


def bootstrap_ci(
    control: pd.Series,
    treatment: pd.Series,
    statistic: Callable[[np.ndarray, np.ndarray], float] = lambda c, t: t.mean() - c.mean(),
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> BootstrapResult:
    """Percentile bootstrap CI on an arbitrary statistic (default: mean difference).

    Parameters
    ----------
    control : pd.Series
        Control-group observations. Null values are dropped before resampling.
    treatment : pd.Series
        Treatment-group observations. Null values are dropped before resampling.
    statistic : Callable[[np.ndarray, np.ndarray], float], optional
        Function `(control_array, treatment_array) -> float` to bootstrap.
        Defaults to the mean difference `treatment.mean() - control.mean()`.
    n_resamples : int, default 10_000
        Number of bootstrap resamples. Must be positive.
    alpha : float, default 0.05
        Two-sided significance level for the percentile CI, must be in `(0, 1)`.
    random_state : int, default 42
        Seed for the random number generator, for reproducibility.

    Returns
    -------
    BootstrapResult
        `point_estimate` on the original data, `ci_low`/`ci_high` percentile
        bounds, plus the `alpha`/`n_resamples`/`random_state` inputs.

    Raises
    ------
    TypeError
        If `control`/`treatment` is not a pandas Series, `statistic` is not
        callable, or `n_resamples`/`alpha`/`random_state` has the wrong type.
    ValueError
        If `control`/`treatment` has no non-null observations, or
        `n_resamples` is not positive, or `alpha` is not in `(0, 1)`.
    """
    _check_series("control", control)
    _check_series("treatment", treatment)
    if not callable(statistic):
        raise TypeError(f"statistic must be callable, got {type(statistic).__name__}")
    _check_common_args(alpha, n_resamples, "n_resamples", random_state)

    control_arr = control.dropna().to_numpy()
    treatment_arr = treatment.dropna().to_numpy()
    if len(control_arr) == 0:
        raise ValueError("control has no non-null observations")
    if len(treatment_arr) == 0:
        raise ValueError("treatment has no non-null observations")

    rng = np.random.default_rng(random_state)
    point_estimate = float(statistic(control_arr, treatment_arr))

    resampled = np.empty(n_resamples)
    for i in range(n_resamples):
        c_sample = rng.choice(control_arr, size=len(control_arr), replace=True)
        t_sample = rng.choice(treatment_arr, size=len(treatment_arr), replace=True)
        resampled[i] = statistic(c_sample, t_sample)

    ci_low, ci_high = np.percentile(resampled, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    return BootstrapResult(
        point_estimate=point_estimate,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        alpha=alpha,
        n_resamples=n_resamples,
        random_state=random_state,
    )


@dataclass
class PermutationResult:
    observed_statistic: float
    p_value: float
    n_permutations: int
    random_state: int


def permutation_test(
    control: pd.Series,
    treatment: pd.Series,
    statistic: Callable[[np.ndarray, np.ndarray], float] = lambda c, t: t.mean() - c.mean(),
    n_permutations: int = 10_000,
    random_state: int = 42,
) -> PermutationResult:
    """Two-sided permutation test: shuffles the group label under H0 of no effect.

    Parameters
    ----------
    control : pd.Series
        Control-group observations. Null values are dropped before permuting.
    treatment : pd.Series
        Treatment-group observations. Null values are dropped before permuting.
    statistic : Callable[[np.ndarray, np.ndarray], float], optional
        Function `(control_array, treatment_array) -> float` to test.
        Defaults to the mean difference `treatment.mean() - control.mean()`.
    n_permutations : int, default 10_000
        Number of label permutations. Must be positive.
    random_state : int, default 42
        Seed for the random number generator, for reproducibility.

    Returns
    -------
    PermutationResult
        `observed_statistic` on the original labeling, two-sided `p_value`,
        plus the `n_permutations`/`random_state` inputs.

    Raises
    ------
    TypeError
        If `control`/`treatment` is not a pandas Series, `statistic` is not
        callable, or `n_permutations`/`random_state` has the wrong type.
    ValueError
        If `control`/`treatment` has no non-null observations, or
        `n_permutations` is not positive.
    """
    _check_series("control", control)
    _check_series("treatment", treatment)
    if not callable(statistic):
        raise TypeError(f"statistic must be callable, got {type(statistic).__name__}")
    if not isinstance(n_permutations, int) or isinstance(n_permutations, bool):
        raise TypeError(f"n_permutations must be an int, got {type(n_permutations).__name__}")
    if n_permutations <= 0:
        raise ValueError("n_permutations must be positive")
    if not isinstance(random_state, int) or isinstance(random_state, bool):
        raise TypeError(f"random_state must be an int, got {type(random_state).__name__}")

    control_arr = control.dropna().to_numpy()
    treatment_arr = treatment.dropna().to_numpy()
    if len(control_arr) == 0:
        raise ValueError("control has no non-null observations")
    if len(treatment_arr) == 0:
        raise ValueError("treatment has no non-null observations")

    rng = np.random.default_rng(random_state)
    observed = float(statistic(control_arr, treatment_arr))

    pooled = np.concatenate([control_arr, treatment_arr])
    n_control = len(control_arr)

    perm_stats = np.empty(n_permutations)
    for i in range(n_permutations):
        shuffled = rng.permutation(pooled)
        perm_stats[i] = statistic(shuffled[:n_control], shuffled[n_control:])

    p_value = float((np.abs(perm_stats) >= abs(observed)).mean())

    return PermutationResult(
        observed_statistic=observed,
        p_value=p_value,
        n_permutations=n_permutations,
        random_state=random_state,
    )


# Cells per vectorised chunk — see the loop in `bootstrap_bca_ci`.
_BCA_CHUNK_CELLS = 4_000_000


def bootstrap_bca_ci(
    control: pd.Series,
    treatment: pd.Series,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> BootstrapResult:
    """Bias-corrected and accelerated bootstrap CI for the mean difference.

    The percentile interval assumes the bootstrap distribution is centred and
    symmetric around the estimate. On a heavy tail it is neither, and the
    interval is then wrong in the same direction as the analytic one it was
    supposed to rescue. BCa corrects both defects: `z0` for the bias, and the
    jackknife acceleration `a` for the skewness.

    Fixed to the mean difference rather than an arbitrary statistic: the
    acceleration term needs a leave-one-out pass, which is O(n) here from
    running sums and O(n * statistic) for anything else.

    Parameters
    ----------
    control : pd.Series
        Control-group observations. Null values are dropped before resampling.
    treatment : pd.Series
        Treatment-group observations. Null values are dropped before resampling.
    n_resamples : int, default 10_000
        Number of bootstrap resamples. Must be positive.
    alpha : float, default 0.05
        Two-sided significance level, must be in `(0, 1)`.
    random_state : int, default 42
        Seed for the random number generator, for reproducibility.

    Returns
    -------
    BootstrapResult
        `point_estimate` on the original data and the adjusted `ci_low`/
        `ci_high`. Falls back to percentile bounds where the correction
        degenerates — a constant sample has no skewness to correct for.

    Raises
    ------
    TypeError
        If `control`/`treatment` is not a pandas Series, or
        `n_resamples`/`alpha`/`random_state` has the wrong type.
    ValueError
        If a group has no non-null observations, `n_resamples` is not
        positive, or `alpha` is not in `(0, 1)`.
    """
    _check_series("control", control)
    _check_series("treatment", treatment)
    _check_common_args(alpha, n_resamples, "n_resamples", random_state)

    control_arr = control.dropna().to_numpy(dtype=float)
    treatment_arr = treatment.dropna().to_numpy(dtype=float)
    if len(control_arr) == 0:
        raise ValueError("control has no non-null observations")
    if len(treatment_arr) == 0:
        raise ValueError("treatment has no non-null observations")

    rng = np.random.default_rng(random_state)
    n_control, n_treatment = len(control_arr), len(treatment_arr)
    point_estimate = float(treatment_arr.mean() - control_arr.mean())

    # Chunked so peak memory is bounded by the cell budget rather than by
    # `n_resamples * n`, which on a real dataset is billions of cells.
    resampled = np.empty(n_resamples)
    per_chunk = max(1, _BCA_CHUNK_CELLS // max(n_control + n_treatment, 1))
    for start in range(0, n_resamples, per_chunk):
        size = min(per_chunk, n_resamples - start)
        control_means = control_arr[rng.integers(0, n_control, (size, n_control))].mean(axis=1)
        treatment_means = treatment_arr[
            rng.integers(0, n_treatment, (size, n_treatment))
        ].mean(axis=1)
        resampled[start : start + size] = treatment_means - control_means

    low, high = _bca_percentiles(
        resampled, point_estimate, control_arr, treatment_arr, alpha
    )
    ci_low, ci_high = np.percentile(resampled, [100 * low, 100 * high])

    return BootstrapResult(
        point_estimate=point_estimate,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        alpha=alpha,
        n_resamples=n_resamples,
        random_state=random_state,
    )


def _jackknife_means(values: np.ndarray) -> np.ndarray:
    """Leave-one-out means, from the total rather than n separate passes."""
    n = len(values)
    return (values.sum() - values) / (n - 1)


def _bca_percentiles(
    resampled: np.ndarray,
    point_estimate: float,
    control_arr: np.ndarray,
    treatment_arr: np.ndarray,
    alpha: float,
) -> tuple[float, float]:
    """The two adjusted percentiles, as fractions in `(0, 1)`."""
    from scipy.stats import norm

    share_below = float((resampled < point_estimate).mean())
    if share_below in (0.0, 1.0):
        # Every resample on one side of the estimate: the correction is
        # infinite and meaningless. A degenerate sample gets the plain
        # interval rather than a bound at the extreme resample.
        return alpha / 2, 1 - alpha / 2
    z0 = norm.ppf(share_below)

    # The jackknife runs over both groups at once: leaving out one control
    # observation and leaving out one treatment observation both perturb the
    # same difference, and the acceleration is a property of that difference.
    control_mean, treatment_mean = control_arr.mean(), treatment_arr.mean()
    influence = np.concatenate(
        [
            treatment_mean - _jackknife_means(control_arr)
            if len(control_arr) > 1
            else np.empty(0),
            _jackknife_means(treatment_arr) - control_mean
            if len(treatment_arr) > 1
            else np.empty(0),
        ]
    )
    if len(influence) == 0:
        return alpha / 2, 1 - alpha / 2

    centred = influence.mean() - influence
    denominator = 6 * (centred**2).sum() ** 1.5
    acceleration = 0.0 if denominator == 0 else float((centred**3).sum() / denominator)

    z_alpha = norm.ppf(alpha / 2)
    z_one_minus = norm.ppf(1 - alpha / 2)
    low = norm.cdf(z0 + (z0 + z_alpha) / (1 - acceleration * (z0 + z_alpha)))
    high = norm.cdf(z0 + (z0 + z_one_minus) / (1 - acceleration * (z0 + z_one_minus)))
    if not (np.isfinite(low) and np.isfinite(high)) or low >= high:
        return alpha / 2, 1 - alpha / 2
    return float(low), float(high)
