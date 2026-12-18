import numpy as np
import pytest

from trustcal.deferral import (
    accuracy_of_deferred,
    confidence,
    deferral_mask,
    risk_coverage_curve,
    simulated_team_accuracy,
    team_accuracy,
)


@pytest.fixture
def toy():
    # Confidence: 0.95, 0.9, 0.8, 0.7, 0.55 (cases ordered most to least confident)
    y_prob = np.array([0.95, 0.10, 0.80, 0.30, 0.55])
    # Predictions:      1,    0,    1,    0,    1
    y_true = np.array([1, 0, 0, 0, 0])  # the 0.80 and 0.55 cases are wrong
    return y_true, y_prob


def test_confidence_is_symmetric():
    np.testing.assert_allclose(confidence([0.1, 0.5, 0.9, 0.0]), [0.9, 0.5, 0.9, 1.0])


def test_deferral_mask_picks_least_confident(toy):
    _, y_prob = toy
    assert deferral_mask(y_prob, 0.0).tolist() == [False] * 5
    assert deferral_mask(y_prob, 0.2).tolist() == [False, False, False, False, True]
    assert deferral_mask(y_prob, 0.4).tolist() == [False, False, False, True, True]
    assert deferral_mask(y_prob, 1.0).all()


def test_deferral_fraction_out_of_range():
    with pytest.raises(ValueError):
        deferral_mask([0.5, 0.6], 1.5)


def test_risk_coverage_curve(toy):
    y_true, y_prob = toy
    rc = risk_coverage_curve(y_true, y_prob)
    np.testing.assert_allclose(rc.coverage, [0.2, 0.4, 0.6, 0.8, 1.0])
    np.testing.assert_allclose(rc.accuracy, [1.0, 1.0, 2 / 3, 3 / 4, 3 / 5])


def test_team_accuracy_endpoints(toy):
    y_true, y_prob = toy
    # No deferral: model alone (3/5). Full deferral: just the human.
    assert team_accuracy(y_true, y_prob, 0.0, human_accuracy=0.9) == pytest.approx(0.6)
    assert team_accuracy(y_true, y_prob, 1.0, human_accuracy=0.9) == pytest.approx(0.9)


def test_team_accuracy_hand_computed(toy):
    y_true, y_prob = toy
    # Defer 2 least confident (one model-wrong, one model-right): model keeps 3 cases,
    # 2 correct; human gets 0.8 * 2 = 1.6 expected correct -> 3.6 / 5.
    assert team_accuracy(y_true, y_prob, 0.4, human_accuracy=0.8) == pytest.approx(3.6 / 5)
    assert accuracy_of_deferred(y_true, y_prob, 0.4) == pytest.approx(0.5)
    assert np.isnan(accuracy_of_deferred(y_true, y_prob, 0.0))


def test_deferral_to_a_weak_human_can_hurt():
    # Model is always right; any deferral to a 70%-accurate human lowers accuracy.
    y_true = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    y_prob = np.array([0.9, 0.2, 0.7, 0.4, 0.6, 0.1, 0.95, 0.3])
    base = team_accuracy(y_true, y_prob, 0.0, 0.7)
    assert base == pytest.approx(1.0)
    assert team_accuracy(y_true, y_prob, 0.25, 0.7) < base


def test_ties_are_averaged_not_order_dependent():
    # Four cases share confidence 0.6; two are right and two wrong. Deferring two
    # of them should give the expected 50% model accuracy on deferred cases,
    # whatever the row order.
    y_prob = np.array([0.99, 0.6, 0.6, 0.4, 0.4])
    y_true = np.array([1, 1, 0, 0, 1])
    reordered = [0, 4, 3, 2, 1]
    a = accuracy_of_deferred(y_true, y_prob, 0.4)
    b = accuracy_of_deferred(y_true[reordered], y_prob[reordered], 0.4)
    assert a == pytest.approx(0.5) and b == pytest.approx(0.5)


def test_monte_carlo_human_matches_analytic_expectation():
    rng = np.random.default_rng(0)
    n = 400
    y_prob = rng.random(n)  # continuous, so no ties
    y_true = (rng.random(n) < y_prob).astype(int)
    analytic = team_accuracy(y_true, y_prob, 0.3, human_accuracy=0.9)
    sims = [simulated_team_accuracy(y_true, y_prob, 0.3, 0.9, rng) for _ in range(2000)]
    assert np.mean(sims) == pytest.approx(analytic, abs=0.002)


def test_invalid_human_accuracy():
    with pytest.raises(ValueError):
        team_accuracy([0, 1], [0.2, 0.8], 0.5, human_accuracy=1.2)
