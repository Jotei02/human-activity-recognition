import numpy as np
import pytest

from training.summarise import ece, interval, macro_f1


def test_macro_f1_matches_a_hand_count():
    # class 0: tp 1, predicted 1, actual 2 -> 2/3; class 1: tp 1, predicted 2, actual 1 -> 2/3
    assert macro_f1(np.array([0, 0, 1]), np.array([0, 1, 1])) == pytest.approx(2 / 3)


def test_ece_is_the_gap_between_confidence_and_accuracy():
    prob = np.tile([0.9, 0.1], (100, 1))
    assert ece(prob, np.array([0] * 90 + [1] * 10)) == pytest.approx(0, abs=1e-9)
    assert ece(prob, np.array([0] * 50 + [1] * 50)) == pytest.approx(0.4)


def test_interval_contains_the_mean():
    m, lo, hi = interval([0.7, 0.8, 0.9])
    assert lo <= m <= hi and m == pytest.approx(0.8)
