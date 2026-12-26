# Old and new buffer under real-device faults

**Result:** ordering data by the sensor's clock recovers every window that the old buffer lost, except in one test: a 90 s
outage with the newest data sent first. It costs the server nothing measurable.

20 recordings from HHAR (6 phones and 4 watches, 2 people, 5 minutes each) were replayed with each fault. "Old" is the
original `SlidingWindow`, which judges data by the server's clock. "New" is `EventTimeWindow`.

| Fault | Windows made: old | new | Same label: old | new | Delay p50 / p99 (s): old | new |
| --- | --- | --- | --- | --- | --- | --- |
| none | 100.0% | 100.0% | 99.9% | 100.0% | 0.0 / 0.01 | 0.0 / 0.0 |
| random delay, 0.5 s on average | 91.8% | 100.0% | 99.8% | 100.0% | 0.42 / 1.45 | 0.47 / 3.03 |
| 10% of batches 5 s late | 80.1% | 100.0% | 98.8% | 100.0% | 0.0 / 0.01 | 0.0 / 5.0 |
| 5% of batches lost | 100.0% | 100.0% | 99.9% | 100.0% | 0.0 / 0.01 | 0.0 / 0.0 |
| 20% of batches sent twice | 100.0% | 100.0% | 99.9% | 100.0% | 0.0 / 0.01 | 0.0 / 0.0 |
| 30 s offline, backlog oldest first | 77.0% | 100.0% | 99.9% | 100.0% | 0.0 / 6.52 | 0.0 / 28.5 |
| 30 s offline, backlog newest first | 68.9% | 100.0% | 99.8% | 100.0% | 0.0 / 0.01 | 0.0 / 32.03 |
| 90 s offline, backlog oldest first | 57.8% | 100.0% | 100.0% | 100.0% | 0.0 / 5.59 | 0.0 / 88.5 |
| 90 s offline, backlog newest first | 54.7% | 98.0% | 100.0% | 100.0% | 0.0 / 0.01 | 0.0 / 90.09 |
| clock 60 s slow | 0.0% | 100.0% | – | 100.0% | – | 0.0 / 0.0 |
| clock 31 min fast | 100.0% | 100.0% | 99.9% | 100.0% | 0.0 / 0.01 | 0.0 / 0.0 |
| one batch with an impossible time | 18.2% | 100.0% | 99.9% | 100.0% | 0.0 / 0.02 | 0.0 / 0.0 |
| as recorded, phones | 70.2% | 100.0% | 97.5% | 100.0% | 0.01 / 6.87 | 1.0 / 94.19 |
| as recorded, watches | 79.4% | 100.0% | 99.7% | 100.0% | 0.0 / 0.03 | 0.0 / 179.0 |

- **Windows made:** share of the windows that could be made from the data that arrived. Data that never arrived is not
  counted against either buffer. The old buffer predicts once per delivery, so its predictions are matched to the nearest second.
- **Same label:** share of those that match the prediction made with all the data at once.
- **Delay:** from the end of the movement to its prediction, without computing time. The new buffer's larger p99 is late
  windows that the old one never produced.
- **As recorded:** the devices' real delivery times. Delay there also includes drift between the two clocks.

## What to notice
- **One impossible timestamp broke the old buffer for the rest of the session** (18% made): it took the far-future time as
  "now", and everything after it looked old.
- **A clock 60 s slow meant no predictions at all.**
- **Repeats:** the old buffer predicted 21% of windows twice when batches were resent. The new one never repeats.
- **The new buffer's limit is 60 s of history** (`LATENESS_S`). In the 90 s newest-first case it loses 2% of windows, and it
  mistakes the old backlog for a clock change.

## Cost
400 users, 50 samples per request, one core for the server, two runs each: 28–30 µs of server CPU per sample for both
buffers, and 3 ms end-to-end p99 for both ([data](buffer_capacity.json)).

## What this does not show
- **Whether the labels are right.** This tests the data path. The model used here was trained on a different
  dataset and scores only 0.12 macro-F1 on HHAR's phones ([decision log](../decisions.md), entry 5).
- **What happens when the server restarts.** Buffers and predictions are still in memory.
- "100%" is measured against a reference built by the new buffer's own windowing code with all data present. It shows
  that delivery order does not matter, not that the windowing itself is right; `tests/test_event_window.py` checks that against
  the original buffer.

Repeat with `python -m replay.evaluate` (table and [data](faults.json)) and `python scripts/buffer_capacity.py`.
