import numpy as np
import pytest

torch = pytest.importorskip("torch")

from training import crossval, models as M          # noqa: E402
from utils.features import extract_features         # noqa: E402

X = np.random.default_rng(0).normal(size=(5, 128, 6)).astype(np.float32)


def test_features_match_the_service():
    want = np.concatenate([extract_features(w) for w in X])
    np.testing.assert_allclose(M.features(X), want, rtol=1e-4, atol=1e-5)


def test_rotation_is_rigid_and_shared_by_both_sensors():
    x = torch.as_tensor(X)
    r = M.random_rotation(x)
    for s in (slice(0, 3), slice(3, 6)):
        torch.testing.assert_close(r[:, :, s].norm(dim=2), x[:, :, s].norm(dim=2), rtol=1e-4, atol=1e-4)
    dot = lambda v: (v[:, :, :3] * v[:, :, 3:]).sum(2)      # noqa: E731
    torch.testing.assert_close(dot(r), dot(x), rtol=1e-3, atol=1e-3)
    # a mirror image would flip the sign of the triple product
    triple = lambda v: torch.linalg.det(v[:, :3, :3])       # noqa: E731
    torch.testing.assert_close(triple(r), triple(x), rtol=1e-2, atol=1e-3)
    assert not torch.allclose(r, x)


def test_upright_input_ignores_the_phones_angle():
    x = torch.as_tensor(X) + torch.tensor([0., 0, 1, 0, 0, 0])      # add gravity
    torch.testing.assert_close(M.upright(M.random_rotation(x)), M.upright(x), rtol=1e-3, atol=1e-3)


def test_scaling_is_inside_the_model():
    net = M.Scaled(torch.nn.Identity(), mean=[1.] * 6, std=[2.] * 6)
    np.testing.assert_allclose(net(torch.as_tensor(X)).numpy(), (X - 1) / 2, rtol=1e-5, atol=1e-6)


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(20000, 6))
    y = np.array([rng.choice(6, p=p) for p in M.softmax(z)])
    assert M.temperature(z * 3, y) == pytest.approx(3, rel=0.1)


def test_folds_never_share_a_person_or_the_held_out_phone(tmp_path, monkeypatch):
    devices = ["nexus4_1", "s3_1", "s3mini_1", "gear_1"]
    rows = [(d, u, c) for d in devices for u in "abcdefghi" for c in range(6)]
    dev, user, y = (np.array(v) for v in zip(*rows))
    np.savez(tmp_path / "w.npz", X=np.zeros((len(y), 128, 6), np.float16), y=y, device=dev, user=user, end=np.arange(len(y)))
    pm, seen = crossval.phone_model(dev), []

    def spy(name, X, turned, y, tr, va, tests, seed, extra=None):
        for part in (tr, va):
            assert set(pm[part]) <= set(crossval.PHONE_MODELS)
        for t in tests.values():
            assert not set(user[t]) & (set(user[tr]) | set(user[va]))
        assert not set(user[tr]) & set(user[va])
        assert not set(pm[tests["new_person_phone"]]) & (set(pm[tr]) | set(pm[va]))
        seen.append(tests["new_person_phone"])
        return {k: np.full((len(i), 6), 1 / 6) for k, i in tests.items()}

    monkeypatch.setattr(crossval, "fit_predict", spy)
    monkeypatch.setattr("sys.argv", ["x", "--model", "cnn", "--windows", str(tmp_path / "w.npz"), "--out", str(tmp_path / "o.npz")])
    crossval.main()
    # across the nine folds every phone window is tested exactly once
    assert sorted(np.concatenate(seen)) == list(np.flatnonzero(pm != "gear"))
