import json

import numpy as np
import pytest

from trustcal.data import load_data
from trustcal.evaluation import out_of_fold_probabilities, score_probabilities
from trustcal.models import CALIBRATION_METHODS, base_models, with_calibration
from trustcal.pipeline import FIGURE_NAMES, run


def test_data_positive_class_is_malignant():
    data = load_data()
    assert data.X.shape == (569, 30)
    assert data.y.sum() == 212  # 212 malignant cases in the WDBC dataset


@pytest.mark.parametrize("method", CALIBRATION_METHODS)
def test_out_of_fold_probabilities_are_valid(method):
    data = load_data()
    model = with_calibration(base_models(fast=True)["Logistic regression"], method)
    p = out_of_fold_probabilities(model, data.X, data.y, n_splits=3, seed=0)
    assert p.shape == data.y.shape
    assert np.all((p >= 0) & (p <= 1))
    scores = score_probabilities(data.y, p)
    assert scores["accuracy"] > 0.9  # a sanity floor, not a performance claim
    assert 0 <= scores["ece"] <= 1


def test_unknown_calibration_method():
    with pytest.raises(ValueError):
        with_calibration(base_models(fast=True)["Naive Bayes"], "temperature")


@pytest.mark.slow
def test_full_pipeline_smoke(tmp_path):
    results = run(tmp_path / "figures", tmp_path / "results", repeats=1, n_splits=3,
                  human_accuracies=(0.9,), fast=True, verbose=False)
    for name in FIGURE_NAMES.values():
        assert (tmp_path / "figures" / name).stat().st_size > 10_000
    saved = json.loads((tmp_path / "results" / "metrics.json").read_text())
    assert saved["best_variant"] == results["best_variant"]
    assert set(saved["models"]) == {"Logistic regression", "Random forest", "Gradient boosting", "Naive Bayes"}
    team = saved["team"]["by_human_accuracy"]["human_0.90"]
    assert 0 <= team["best_defer_fraction"] <= 0.5
    assert team["best_team_accuracy"] >= saved["team"]["model_alone_accuracy"] - 1e-12
