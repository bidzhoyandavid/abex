"""Checks that ask whether a method is trustworthy *on this data*, rather than
whether the data satisfies a textbook assumption.
"""

from abex.validation.calibration import (
    AACalibration,
    BootstrapShape,
    aa_welch_fpr,
    bootstrap_diff_shape,
)

__all__ = [
    "AACalibration",
    "BootstrapShape",
    "aa_welch_fpr",
    "bootstrap_diff_shape",
]
