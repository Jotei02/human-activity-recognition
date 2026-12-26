"""
Replay real recordings under delivery faults, with the original buffer and the event-time buffer.

    python -m replay.evaluate                 # -> docs/results/faults.json and a table

Runs in simulated time, so 5 minutes of data take seconds. For every fault, the reference is the set of
windows that could be made from the data that arrived, if all of it were available at once:

    made       share of those windows that were predicted
    same       of those made, share with the same label as the reference
    repeated   predictions for a window that was already predicted, as a share of the reference
    delay      from the end of the movement window to its prediction, excluding computing time

This tests the data path, not the model: whether the model is right on HHAR is a separate question.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from replay.faults import FAULTS, Delivery, on_schedule
from replay.hhar import PHONES, WATCHES, load

T0 = 1_700_000_000.0             # whole number, so window ends stay on whole seconds
SHIFT = {"clock 60 s slow": -60.0, "clock 31 min fast": 1860.0}


def label_of(predictor, window):
    from utils.features import extract_features
    return predictor.predict(extract_features(window).astype(np.float32))[0]


def reference(stream, predictor):
    from utils.event_window import EventTimeWindow
    w = EventTimeWindow(lateness=1e9, max_forward_jump=1e12)
    t, x = np.concatenate([d.t for d in stream]), np.concatenate([d.x for d in stream])
    return {round(o.end): label_of(predictor, o.data) for o in w.add(t, x)}


def play_event_time(stream, predictor):
    from utils.event_window import EventTimeWindow
    w = EventTimeWindow()
    return [(o.end, d.sent, label_of(predictor, o.data)) for d in stream for o in w.add(d.t, d.x)]


def play_server_clock(stream, predictor):
    import utils.buffer as ub
    now, out = [0.0], []
    real, ub.time = ub.time, type("Clock", (), {"time": staticmethod(lambda: now[0])})
    try:
        w = ub.SlidingWindow(6)
        for d in stream:
            now[0] = d.sent
            w.append_many(d.t.tolist(), d.x)
            if w.is_full():
                data = w.get_window()
                if data is not None:
                    out.append((w._data[-1][0], d.sent, label_of(predictor, data)))
    finally:
        ub.time = real
    return out


def score(made, ref, shift):
    seen, same, delay, extra = set(), 0, [], 0
    for end, sent, label in made:
        k = round(end)
        if k in seen:
            extra += 1
        elif k in ref:
            seen.add(k)
            same += label == ref[k]
            delay.append(sent - (end - shift))
    return {"reference": len(ref), "made": len(seen), "same": same, "repeated": extra, "delay": delay}


def one_device(args):
    device, user, seconds = args
    from utils.predictor import ONNXPredictor
    predictor = ONNXPredictor("model/mlp_model.onnx", "model/scaler.pkl")
    rec = load(device, user)
    if rec is None:
        return device, user, None
    t, arrival, x, _ = rec
    order = np.argsort(t, kind="stable")
    ts, keep = np.unique(t[order], return_index=True)
    xs = x[order][keep]
    # The middle of the recording: it has movement, while the start is mostly standing.
    a = np.floor(ts[len(ts) // 2]) - seconds / 2
    m = (ts >= a) & (ts < a + seconds)
    clean = on_schedule(ts[m] - np.floor(a) + T0, xs[m])
    res = {}
    for name, fault in FAULTS.items():
        s = fault(clean, np.random.default_rng(0))
        shift = SHIFT.get(name, 0.0)
        good = [d for d in s if abs(d.t[-1] - shift - T0) < 1e5]        # impossible times cannot be recovered
        ref = reference(good, predictor)
        res[name] = {"server_clock": score(play_server_clock(s, predictor), ref, shift),
                     "event_time": score(play_event_time(s, predictor), ref, shift)}
    # As recorded: real arrival times and the device's own clock, whose offset is set to zero at the start.
    m = (arrival >= np.median(arrival) - seconds / 2) & (arrival < np.median(arrival) + seconds / 2)
    if m.sum() > 1000:
        ta, tt, xx = arrival[m], t[m], x[m]
        base = np.floor(ta[0])
        tt = tt - tt[0] + (ta[0] - base)
        k = np.floor(ta - base)
        s = [Delivery(T0 + kk + 1, tt[k == kk] + T0, xx[k == kk]) for kk in np.unique(k)]
        ref = reference(s, predictor)
        res["as recorded"] = {"server_clock": score(play_server_clock(s, predictor), ref, 0.0),
                              "event_time": score(play_event_time(s, predictor), ref, 0.0)}
    return device, user, res


def pool(rows):
    n, made = sum(r["reference"] for r in rows), sum(r["made"] for r in rows)
    d = np.concatenate([r["delay"] for r in rows]) if made else np.empty(0)
    return {"reference": n, "made": round(made / n, 4), "same": round(sum(r["same"] for r in rows) / made, 4) if made else None,
            "repeated": round(sum(r["repeated"] for r in rows) / n, 4),
            "delay_p50_s": round(float(np.percentile(d, 50)), 2) if made else None,
            "delay_p99_s": round(float(np.percentile(d, 99)), 2) if made else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--users", nargs="+", default=["a", "c"])
    p.add_argument("--seconds", type=float, default=300)
    p.add_argument("--out", default="docs/results/faults")
    a = p.parse_args()
    jobs = [(d, u, a.seconds) for u in a.users for d in PHONES + WATCHES]
    with ProcessPoolExecutor(2) as ex:
        got = [r for r in ex.map(one_device, jobs) if r[2]]
    out = {"streams": [f"{d}/{u}" for d, u, _ in got], "seconds": a.seconds, "results": {}}
    for name in [*FAULTS, "as recorded"]:
        for who, devs in (("all", PHONES + WATCHES),) if name != "as recorded" else (("phones", PHONES), ("watches", WATCHES)):
            rows = [r[name] for d, _, r in got if name in r and d in devs]
            key = name if who == "all" else f"{name}, {who}"
            out["results"][key] = {b: pool([r[b] for r in rows]) for b in ("server_clock", "event_time")}
    Path(a.out + ".json").write_text(json.dumps(out, indent=1))
    pct = lambda v: "–" if v is None else f"{100 * v:.1f}%"                                       # noqa: E731
    sec = lambda r: "–" if r["delay_p50_s"] is None else f"{r['delay_p50_s']} / {r['delay_p99_s']}"  # noqa: E731
    lines = ["| Fault | Windows made: old | new | Same label: old | new | Delay p50 / p99 (s): old | new |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for k, r in out["results"].items():
        o, n = r["server_clock"], r["event_time"]
        lines.append(f"| {k} | {pct(o['made'])} | {pct(n['made'])} | {pct(o['same'])} | {pct(n['same'])} | {sec(o)} | {sec(n)} |")
    print(len(got), "streams\n" + "\n".join(lines))
    print("repeated:", {k: (r["server_clock"]["repeated"], r["event_time"]["repeated"]) for k, r in out["results"].items()})


if __name__ == "__main__":
    main()
