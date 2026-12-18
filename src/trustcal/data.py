"""Dataset loading.

I use scikit-learn's bundled Wisconsin Diagnostic Breast Cancer dataset so the
project runs offline. In the raw data, 0 = malignant and 1 = benign. I flip the
labels so that the positive class (1) is *malignant*, which is the event a
clinician would actually want flagged, and makes "probability of malignancy"
the score being calibrated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer


@dataclass(frozen=True)
class Dataset:
    X: pd.DataFrame
    y: np.ndarray
    feature_names: list[str]
    positive_label: str


def load_data() -> Dataset:
    """Return features and labels with 1 = malignant, 0 = benign."""
    raw = load_breast_cancer(as_frame=True)
    X = raw.data.copy()
    y = (raw.target.to_numpy() == 0).astype(int)  # 0 in the raw data is malignant
    return Dataset(X=X, y=y, feature_names=list(X.columns), positive_label="malignant")
