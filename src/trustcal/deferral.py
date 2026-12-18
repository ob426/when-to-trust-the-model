"""Selective prediction and human-AI team simulation.

The model keeps the cases it is most confident about and defers the rest to a
human reviewer. Human performance here is an *assumption* supplied by the
caller, not something measured from data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def confidence(y_prob) -> np.ndarray:
    """Confidence in the predicted label for a binary classifier: max(p, 1 - p)."""
    p = np.asarray(y_prob, dtype=float)
    return np.maximum(p, 1.0 - p)


def predict_labels(y_prob, threshold: float = 0.5) -> np.ndarray:
    return (np.asarray(y_prob, dtype=float) >= threshold).astype(int)


def deferral_mask(y_prob, defer_fraction: float) -> np.ndarray:
    """Boolean mask of cases to send to a human.

    The ``round(defer_fraction * n)`` least-confident cases are deferred. This
    is the operational rule, so ties are broken deterministically by a stable
    sort (row order). The summary metrics below average over ties instead.
    """
    conf = confidence(y_prob)
    n = conf.size
    k = _n_deferred(n, defer_fraction)
    mask = np.zeros(n, dtype=bool)
    if k > 0:
        order = np.argsort(conf, kind="stable")  # least confident first
        mask[order[:k]] = True
    return mask


def expected_cumulative_correct(y_true, y_prob) -> np.ndarray:
    """Expected number of correct model decisions among its k most confident cases.

    Returns an array of length n + 1 (index k = cases kept). Calibrators such as
    isotonic regression produce many tied scores, and an arbitrary tie-break
    would make the curves depend on the order of the rows. Within a group of
    tied confidences I therefore use the group's average correctness, which is
    the expected value under random tie-breaking.
    """
    y_true = np.asarray(y_true).astype(int)
    correct = (predict_labels(y_prob) == y_true).astype(float)
    conf = confidence(y_prob)
    order = np.argsort(-conf, kind="stable")
    conf_sorted, correct_sorted = conf[order], correct[order]
    # Replace each case's correctness with its tie-group mean.
    _, group_start, group_size = np.unique(-conf_sorted, return_index=True, return_counts=True)
    smoothed = np.empty_like(correct_sorted)
    for start, size in zip(group_start, group_size):
        smoothed[start:start + size] = correct_sorted[start:start + size].mean()
    return np.concatenate([[0.0], np.cumsum(smoothed)])


@dataclass(frozen=True)
class RiskCoverage:
    coverage: np.ndarray  # fraction of cases the model answers
    accuracy: np.ndarray  # model accuracy on the answered cases


def risk_coverage_curve(y_true, y_prob) -> RiskCoverage:
    """Accuracy of the model on its k most confident cases, for k = 1..n."""
    cum = expected_cumulative_correct(y_true, y_prob)
    n = cum.size - 1
    k = np.arange(1, n + 1)
    return RiskCoverage(coverage=k / n, accuracy=cum[1:] / k)


def _n_deferred(n: int, defer_fraction: float) -> int:
    if not 0.0 <= defer_fraction <= 1.0:
        raise ValueError("defer_fraction must be in [0, 1]")
    return int(round(defer_fraction * n))


def team_accuracy(y_true, y_prob, defer_fraction: float, human_accuracy: float) -> float:
    """Expected accuracy of a model + human team.

    The model answers the cases it is most confident about; each of the
    ``round(defer_fraction * n)`` deferred cases is answered correctly by the
    human with probability ``human_accuracy``, independently of the case. This
    is the analytic expectation, so no randomness is needed.
    """
    if not 0.0 <= human_accuracy <= 1.0:
        raise ValueError("human_accuracy must be in [0, 1]")
    cum = expected_cumulative_correct(y_true, y_prob)
    n = cum.size - 1
    d = _n_deferred(n, defer_fraction)
    return float((cum[n - d] + human_accuracy * d) / n)


def simulate_human(y_true, human_accuracy: float, rng: np.random.Generator) -> np.ndarray:
    """Draw simulated human labels that are correct with probability ``human_accuracy``."""
    y_true = np.asarray(y_true).astype(int)
    correct = rng.random(y_true.size) < human_accuracy
    return np.where(correct, y_true, 1 - y_true)


def simulated_team_accuracy(
    y_true, y_prob, defer_fraction: float, human_accuracy: float, rng: np.random.Generator
) -> float:
    """One Monte Carlo realisation of team accuracy (used to sanity-check the analytic version)."""
    y_true = np.asarray(y_true).astype(int)
    mask = deferral_mask(y_prob, defer_fraction)
    final = predict_labels(y_prob)
    final[mask] = simulate_human(y_true[mask], human_accuracy, rng)
    return float(np.mean(final == y_true))


def team_accuracy_curve(y_true, y_prob, defer_fractions, human_accuracy: float) -> np.ndarray:
    return np.array([team_accuracy(y_true, y_prob, f, human_accuracy) for f in defer_fractions])


def accuracy_of_deferred(y_true, y_prob, defer_fraction: float) -> float:
    """Expected model accuracy on just the cases it would defer (nan if none are deferred)."""
    cum = expected_cumulative_correct(y_true, y_prob)
    n = cum.size - 1
    d = _n_deferred(n, defer_fraction)
    if d == 0:
        return float("nan")
    return float((cum[n] - cum[n - d]) / d)
