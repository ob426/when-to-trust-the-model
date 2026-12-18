"""Permutation feature importance."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def permutation_importance_table(
    fitted_model, X_test: pd.DataFrame, y_test: np.ndarray, n_repeats: int = 30, seed: int = 0,
    scoring: str = "neg_brier_score",
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return a sorted summary table and the raw per-repeat importances.

    Importance is the drop in score when one feature is shuffled. I score on
    the Brier score rather than accuracy because accuracy barely moves on this
    dataset, whereas the Brier score also reflects damage to the probabilities.
    """
    result = permutation_importance(
        fitted_model, X_test, y_test, n_repeats=n_repeats, random_state=seed, scoring=scoring
    )
    table = (
        pd.DataFrame(
            {
                "feature": X_test.columns,
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    order = np.argsort(-result.importances_mean)
    return table, result.importances[order]
