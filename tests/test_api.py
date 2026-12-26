"""Input to output through the real app: send sensor data, read predictions back."""
import os
import sys
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)                                    # the app opens model/ by relative path
from inference.api.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def send(client, user, t0, seconds):
    for k in range(seconds):
        ts = (t0 + k + (np.arange(50) + .5) / 50).tolist()
        r = client.post("/ingest_batch", json={"user_id": user, "ts": ts, "samples": [[0, 0, 1, 0, 0, 0]] * 50})
        assert r.status_code == 200


def history(client, user, n):
    for _ in range(100):                          # workers run behind the queue
        r = client.get(f"/devices/{user}/history")
        if r.status_code == 200 and len(r.json()["predictions"]) >= n:
            break
        time.sleep(0.02)
    return r.json()["predictions"]


def test_predictions_can_be_read_back(client):
    send(client, 1, 5000.0, 10)
    rows = history(client, 1, 8)
    assert [r["window_end"] for r in rows] == [5000.0 + k for k in range(3, 11)]
    now = client.get("/devices/1/latest").json()
    assert now["window_end"] == 5010.0 and now["activity"] and now["model_version"]


def test_backlog_from_an_hour_ago_is_served(client):
    send(client, 2, float(int(time.time()) - 3600), 6)
    assert len(history(client, 2, 4)) == 4


def test_unknown_device_is_404_and_bad_numbers_are_422(client):
    assert client.get("/devices/999/latest").status_code == 404
    body = '{"user_id": 3, "ts": [NaN], "samples": [[0,0,1,0,0,0]]}'
    r = client.post("/ingest_batch", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_one_odd_window_does_not_flip_the_activity():
    from utils.store import PredictionStore
    s = PredictionStore(["SIT", "WALK"], uncertain_below=0.7)
    for i, p in enumerate([[.9, .1], [.8, .2], [.3, .7]]):
        s.add("d", i, 0, p, 0)
    now = s.latest("d")
    assert now["label"] == "WALK" and now["activity"] == "SIT"
    assert now["activity_confidence"] == pytest.approx(2 / 3, abs=1e-3) and now["uncertain"]
    s.add("d", 1.5, 0, [1, 0], 0)                 # late: sorted into place, not shown as newest
    assert s.latest("d")["window_end"] == 2 and not s.latest("d")["uncertain"]


def test_answers_from_before_a_pause_or_a_clock_change_are_not_averaged_in():
    from utils.store import PredictionStore
    s = PredictionStore(["SIT", "WALK"])
    s.add("d", 9, 0, [1, 0], 0), s.add("d", 10, 0, [1, 0], 0), s.add("d", 40, 0, [.4, .6], 0)
    assert s.latest("d")["activity"] == "WALK"
    s.add("d", 41, 0, [0, 1], 0), s.add("d", 5, 1, [1, 0], 0)      # clock restarted
    assert s.latest("d")["activity"] == "SIT"
