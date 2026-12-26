import numpy as np

from training.switching import STEPS, delay, pairs, spliced


def test_windows_slide_from_the_old_activity_into_the_new_one():
    a, b = np.zeros((1, 512, 6)), np.ones((1, 512, 6))
    w = spliced(a, b, 128)
    share_new = dict(zip(STEPS, w[:, :, 0].mean(1)))
    assert share_new[0] == 0 and share_new[-2] == 0
    assert share_new[1] == 50 / 128
    assert share_new[3] == 1 and share_new[10] == 1
    assert spliced(a, b, 512).shape == (len(STEPS), 512, 6)


def test_delay_ignores_a_right_answer_that_does_not_last():
    c = np.zeros((3, len(STEPS)), bool)
    c[0, STEPS >= 1.5] = True
    c[1, STEPS >= 4] = c[1, STEPS == 1] = True
    assert list(delay(c)) == [1.5, 4, np.inf]


def test_pairs_stay_within_one_person_and_phone():
    dev, user, y = np.repeat(["p", "q"], 60), np.tile(["a", "b", "c"], 40), np.arange(120) // 7 % 6
    keep = user != "c"
    A, B = pairs(y, dev, user, keep)
    assert (y[A] != y[B]).all() and (dev[A] == dev[B]).all() and (user[A] == user[B]).all() and keep[A].all()
