import numpy as np
import pytest

torch = pytest.importorskip("torch")

from training.models import random_rotation, upright as upright_torch    # noqa: E402
from utils.rich_features import _per_signal, rich, upright              # noqa: E402

X = (np.random.default_rng(0).normal(size=(6, 128, 6)) + [0, 0, 5, 0, 0, 0]).astype(np.float32)


def test_upright_features_ignore_the_phones_angle_and_the_full_set_does_not():
    turned = random_rotation(torch.as_tensor(X)).numpy()
    np.testing.assert_allclose(rich(turned, upright_only=True), rich(X, upright_only=True), rtol=0.02, atol=0.02)
    assert not np.allclose(rich(turned), rich(X), rtol=0.02, atol=0.02)


def test_finds_the_step_rate():
    t = np.arange(128) / 50
    s = np.sin(2 * np.pi * 1.95 * t)[None, :, None].astype(np.float32)
    assert _per_signal(s)[0, 14] == pytest.approx(1.95, abs=0.2)     # column 14: strongest frequency


def test_a_phone_lying_still_gives_finite_numbers():
    assert np.isfinite(rich(np.zeros((2, 128, 6), np.float32))).all()


def test_numpy_and_torch_agree_on_which_way_is_up():
    np.testing.assert_allclose(upright(X), upright_torch(X).numpy(), rtol=1e-4, atol=1e-4)
