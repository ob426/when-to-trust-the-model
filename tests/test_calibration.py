import numpy as np
import pytest
from sklearn.calibration import calibration_curve

from trustcal.calibration import (
    expected_calibration_error,
    maximum_calibration_error,
    reliability_bins,
)


def test_perfectly_calibrated_toy_example_has_zero_ece():
    # 10 cases at p=0.2 with 2 positives, 10 cases at p=0.7 with 7 positives.
    y_prob = np.array([0.2] * 10 + [0.7] * 10)
    y_true = np.array([1] * 2 + [0] * 8 + [1] * 7 + [0] * 3)
    assert expected_calibration_error(y_true, y_prob, n_bins=10) == pytest.approx(0.0)


def test_maximally_overconfident_model():
    # Always says 100% malignant, but only half the cases are malignant.
    y_true = np.array([0, 1] * 50)
    y_prob = np.ones(100)
    assert expected_calibration_error(y_true, y_prob) == pytest.approx(0.5)
    assert maximum_calibration_error(y_true, y_prob) == pytest.approx(0.5)


def test_hand_computed_ece():
    # Bin [0.0, 0.5): predictions 0.1, 0.3 -> mean 0.2; labels 0, 1 -> 0.5; gap 0.3
    # Bin [0.5, 1.0]: predictions 0.6, 0.8, 1.0 -> mean 0.8; labels 1, 1, 1 -> 1.0; gap 0.2
    # ECE = 2/5 * 0.3 + 3/5 * 0.2 = 0.24 ; MCE = 0.3
    y_prob = np.array([0.1, 0.3, 0.6, 0.8, 1.0])
    y_true = np.array([0, 1, 1, 1, 1])
    assert expected_calibration_error(y_true, y_prob, n_bins=2) == pytest.approx(0.24)
    assert maximum_calibration_error(y_true, y_prob, n_bins=2) == pytest.approx(0.3)


def test_bin_edges_are_left_closed_and_one_goes_in_last_bin():
    bins = reliability_bins([0, 0, 1, 1], [0.0, 0.1, 0.9999, 1.0], n_bins=10)
    assert bins.counts.tolist() == [1, 1, 0, 0, 0, 0, 0, 0, 0, 2]
    assert bins.counts.sum() == 4


def test_single_bin_ece_is_gap_between_means():
    rng = np.random.default_rng(0)
    y_prob = rng.random(200)
    y_true = rng.integers(0, 2, 200)
    expected = abs(y_prob.mean() - y_true.mean())
    assert expected_calibration_error(y_true, y_prob, n_bins=1) == pytest.approx(expected)


def test_matches_sklearn_calibration_curve():
    rng = np.random.default_rng(1)
    y_prob = rng.random(1000)
    y_true = (rng.random(1000) < y_prob**1.5).astype(int)  # deliberately miscalibrated
    bins = reliability_bins(y_true, y_prob, n_bins=10)
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")
    mask = bins.counts > 0
    np.testing.assert_allclose(bins.observed_frequency[mask], prob_true)
    np.testing.assert_allclose(bins.mean_predicted[mask], prob_pred)


def test_ece_detects_miscalibration_and_is_bounded():
    rng = np.random.default_rng(2)
    p = rng.random(5000)
    y_calibrated = (rng.random(5000) < p).astype(int)
    y_miscal = (rng.random(5000) < p**3).astype(int)
    ece_good = expected_calibration_error(y_calibrated, p)
    ece_bad = expected_calibration_error(y_miscal, p)
    assert 0.0 <= ece_good < 0.03
    assert ece_bad > 0.1
    assert ece_bad <= 1.0


@pytest.mark.parametrize(
    "y_true, y_prob",
    [([0, 1], [0.5]), ([0, 1], [0.2, 1.2]), ([0, 2], [0.2, 0.3]), ([], [])],
)
def test_invalid_inputs_raise(y_true, y_prob):
    with pytest.raises(ValueError):
        expected_calibration_error(y_true, y_prob)
