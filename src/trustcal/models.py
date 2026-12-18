"""Model and calibration-wrapper factories."""

from __future__ import annotations

from sklearn.base import ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CALIBRATION_METHODS = ("uncalibrated", "sigmoid", "isotonic")


def base_models(random_state: int = 0, fast: bool = False) -> dict[str, ClassifierMixin]:
    """The four base classifiers compared throughout the project.

    ``fast=True`` uses smaller ensembles; it exists only to keep the test suite quick.
    """
    n_trees = 50 if fast else 300
    n_boost = 50 if fast else 100
    return {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000)
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=n_trees, random_state=random_state, n_jobs=-1
        ),
        "Gradient boosting": GradientBoostingClassifier(n_estimators=n_boost, random_state=random_state),
        "Naive Bayes": GaussianNB(),
    }


def with_calibration(model: ClassifierMixin, method: str, cv: int = 5) -> ClassifierMixin:
    """Wrap a model in post-hoc calibration.

    ``method`` is one of ``"uncalibrated"``, ``"sigmoid"`` (Platt scaling) or
    ``"isotonic"``. Calibration is fitted with internal cross-validation on the
    training data only, so the outer test fold is never seen.
    """
    if method not in CALIBRATION_METHODS:
        raise ValueError(f"Unknown calibration method: {method!r}")
    if method == "uncalibrated":
        return clone(model)
    return CalibratedClassifierCV(clone(model), method=method, cv=cv)
