"""Calibration metrics.

Expected calibration error (ECE) is implemented from scratch here rather than
taken from a library, so the binning behaviour is explicit and tested.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReliabilityBins:
    """Per-bin summary used for both ECE and reliability diagrams."""

    bin_edges: np.ndarray  # shape (n_bins + 1,)
    mean_predicted: np.ndarray  # mean predicted probability per bin (nan if empty)
    observed_frequency: np.ndarray  # fraction of positives per bin (nan if empty)
    counts: np.ndarray  # number of samples per bin


def _validate(y_true, y_prob) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if y_true.shape != y_prob.shape:
        raise ValueError("y_true and y_prob must have the same length")
    if y_true.size == 0:
        raise ValueError("Inputs must not be empty")
    if np.any((y_prob < 0) | (y_prob > 1)):
        raise ValueError("Probabilities must lie in [0, 1]")
    if not np.all(np.isin(y_true, (0.0, 1.0))):
        raise ValueError("y_true must be binary (0/1)")
    return y_true, y_prob


def reliability_bins(y_true, y_prob, n_bins: int = 10) -> ReliabilityBins:
    """Group predictions into ``n_bins`` equal-width bins over [0, 1].

    Bins are left-closed and right-open, except the last bin, which also
    includes 1.0. So with 10 bins, 0.1 falls in the second bin and 1.0 in the
    tenth.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    y_true, y_prob = _validate(y_true, y_prob)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # np.digitize with the interior edges gives indices 0..n_bins-1, and puts
    # exactly 1.0 in the final bin.
    idx = np.digitize(y_prob, edges[1:-1], right=False)
    counts = np.bincount(idx, minlength=n_bins)
    sum_pred = np.bincount(idx, weights=y_prob, minlength=n_bins)
    sum_true = np.bincount(idx, weights=y_true, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_pred = np.where(counts > 0, sum_pred / counts, np.nan)
        obs_freq = np.where(counts > 0, sum_true / counts, np.nan)
    return ReliabilityBins(edges, mean_pred, obs_freq, counts)


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """Binary expected calibration error with equal-width bins.

    ECE = sum_b (n_b / N) * |mean predicted probability_b - observed positive rate_b|

    ``y_prob`` is the predicted probability of the positive class. Empty bins
    contribute nothing.
    """
    bins = reliability_bins(y_true, y_prob, n_bins=n_bins)
    mask = bins.counts > 0
    weights = bins.counts[mask] / bins.counts.sum()
    gaps = np.abs(bins.mean_predicted[mask] - bins.observed_frequency[mask])
    return float(np.sum(weights * gaps))


def maximum_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """Largest absolute gap between confidence and frequency over non-empty bins."""
    bins = reliability_bins(y_true, y_prob, n_bins=n_bins)
    mask = bins.counts > 0
    return float(np.max(np.abs(bins.mean_predicted[mask] - bins.observed_frequency[mask])))
