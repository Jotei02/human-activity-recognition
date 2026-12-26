# Two open questions, answered (2026-12-26)

See also: [what real device timestamps look like](hhar.md), and [the old and new buffer under faults](late_data.md).

Machine: Intel Core i5-13420H, WSL2, Python 3.12, sharing two cores. These numbers are for comparison within each table,
not with the load test in the main README, which had the whole CPU.

## 1. Why did batched mode sometimes drop 4–5% of windows?
**A pause in the load generator can cause it, with no data lost.** It stamped samples when a batch was *sent*, so a 1 s
pause became a 1 s hole in the sensor timestamps, and the server correctly rejected those windows.

40 users, 50 samples per request, 25 s, one run each:

| Fault | Samples stamped | Windows dropped | Largest gap |
| --- | --- | --- | --- |
| none | when sent | 0 | – |
| generator frozen for 1 s | when sent | 7.4% | 1.02 s |
| generator frozen for 1 s | on the sensor's schedule | 0 | – |
| one batch per user really lost | when sent | 4.5% | 1.02 s |
| one batch per user really lost | on the sensor's schedule | 4.5% | 1.02 s |

The load generator now uses the sensor's schedule by default. Real losses are still caught.

**What this does not prove:** that the original runs hit such a pause. The gap size matches, but those logs are gone, and
a lost batch looks the same.

Data: [dropped_windows.json](dropped_windows.json). Repeat one row with
`python load_test.py --users 40 --batch-size 50 --duration 25 --stamps sent --stall 10 1` against a fresh server.

## 2. Is single-sample mode limited by HTTP or by predictions?
**Both, about equally.** 80 users, 15 s, server and load generator on one core each. Median of 3 runs (range):

| Mode | Requests | Predictions | Rate per user (target 50 Hz) | Server CPU per sample |
| --- | --- | --- | --- | --- |
| single | every sample | every sample | 26.1 (25.9–26.4) | 487 µs (485–489) |
| per_sample | every 50 samples | every sample | 41.6 (40.6–41.6) | 291 µs (290–298) |
| per_batch | every 50 samples | every 50 samples | 50.0 (50.0–50.0) | 59 µs (58–61) |

- Sending 50 samples per request saves about 196 µs per sample.
- Predicting once per batch, with one buffer update instead of 50, saves about another 232 µs.
- Request batching alone was not enough to reach 50 Hz on one core.
- The server's core was full in the first two modes and the load generator's was at most half used, so the server was the
  limit.

Data: [bottleneck.json](bottleneck.json). Repeat with `python scripts/bottleneck.py`.
