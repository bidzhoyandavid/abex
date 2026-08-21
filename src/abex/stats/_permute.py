"""Vectorised label permutation for the two-sample Welch statistic.

Shared by two callers that ask different questions of the same machinery: the
calibration check (how often does the analytic p-value fire under the null?)
and the permutation test itself (where does the observed statistic sit in the
permutation distribution?).

Chunked rather than one big matrix, so peak memory is bounded by the cell
budget instead of tracking `n_permutations * n`.
"""

from __future__ import annotations

import numpy as np

# ~60MB across the index and value matrices at any n.
CHUNK_CELLS = 4_000_000


def chunk_sizes(total: int, width: int) -> list[int]:
    per_chunk = max(1, CHUNK_CELLS // max(width, 1))
    full, rest = divmod(total, per_chunk)
    return [per_chunk] * full + ([rest] if rest else [])


def welch_from_moments(
    c_sum: np.ndarray, c_sq: np.ndarray, n_c: int, t_sum: np.ndarray, t_sq: np.ndarray, n_t: int
) -> tuple[np.ndarray, np.ndarray]:
    """Welch statistic and its Satterthwaite df, from per-split sums.

    Sums rather than means because the permutation loop already has them: the
    variance follows from the sum of squares without a second pass over the
    values, which is what keeps this one pass per chunk.
    """
    c_mean, t_mean = c_sum / n_c, t_sum / n_t
    c_var = (c_sq - n_c * c_mean**2) / (n_c - 1)
    t_var = (t_sq - n_t * t_mean**2) / (n_t - 1)
    # Clipped, not guarded: a chunk where one permutation lands on a constant
    # split should not take the rest of the chunk with it.
    c_se, t_se = np.clip(c_var, 0, None) / n_c, np.clip(t_var, 0, None) / n_t
    with np.errstate(invalid="ignore", divide="ignore"):
        statistic = (t_mean - c_mean) / np.sqrt(c_se + t_se)
        df = (c_se + t_se) ** 2 / (c_se**2 / (n_c - 1) + t_se**2 / (n_t - 1))
    # A zero-variance split carries no evidence of a difference, rather than
    # perfect evidence of one.
    return np.nan_to_num(statistic, nan=0.0, posinf=0.0, neginf=0.0), np.nan_to_num(df, nan=1.0)


def permuted_welch(
    pooled: np.ndarray, n_c: int, n_permutations: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Welch statistic and df for `n_permutations` random relabellings."""
    total = len(pooled)
    n_t = total - n_c
    base = np.arange(total)

    statistic = np.empty(n_permutations)
    degrees = np.empty(n_permutations)
    filled = 0
    for size in chunk_sizes(n_permutations, total):
        idx = rng.permuted(np.broadcast_to(base, (size, total)), axis=1)
        values = pooled[idx]
        c, t = values[:, :n_c], values[:, n_c:]
        stat, df = welch_from_moments(
            c.sum(axis=1), (c**2).sum(axis=1), n_c, t.sum(axis=1), (t**2).sum(axis=1), n_t
        )
        statistic[filled : filled + size] = stat
        degrees[filled : filled + size] = df
        filled += size
    return statistic, degrees
