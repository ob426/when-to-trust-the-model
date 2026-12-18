"""Out-of-fold evaluation with repeated stratified cross-validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, clone
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .calibration import expected_calibration_error, maximum_calibration_error


def out_of_fold_probabilities(
    model: ClassifierMixin, X: pd.DataFrame, y: np.ndarray, n_splits: int = 5, seed: int = 0
) -> np.ndarray:
    """Positive-class probability for every sample, each predicted by a model
    that never saw it during training (including during calibration)."""
    oof = np.empty(len(y), dtype=float)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, test_idx in skf.split(X, y):
        fitted = clone(model).fit(X.iloc[train_idx], y[train_idx])
        oof[test_idx] = fitted.predict_proba(X.iloc[test_idx])[:, 1]
    return oof


def score_probabilities(y_true, y_prob, n_bins: int = 10) -> dict[str, float]:
    y_prob_clipped = np.clip(y_prob, 1e-15, 1 - 1e-15)
    return {
        "accuracy": float(accuracy_score(y_true, (y_prob >= 0.5).astype(int))),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob_clipped)),
        "ece": expected_calibration_error(y_true, y_prob, n_bins=n_bins),
        "mce": maximum_calibration_error(y_true, y_prob, n_bins=n_bins),
    }


def summarise(per_repeat: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Mean and standard deviation of each metric across repeats."""
    frame = pd.DataFrame(per_repeat)
    return {
        col: {"mean": float(frame[col].mean()), "std": float(frame[col].std(ddof=1)) if len(frame) > 1 else 0.0}
        for col in frame.columns
    }
