# Future work

What has been decided and why is in the [decision log](docs/decisions.md).

Prioritised by how much each item improves the project for the effort. Items marked **(known issue)** are open problems from the README.

## 1. Close the open questions (highest value, small effort)

1. ~~Explain the dropped windows.~~ Done 2026-12-26: see [docs/results](docs/results/README.md).
2. ~~Control experiment for the bottleneck.~~ Done 2026-12-26: HTTP and predictions cost about the same.
3. **Repeat each quoted load-test row 3 times** and report the median with the range. The 40-user p99 varied between 2 and 8 ms across runs.
4. **Train/serve parity test.** Replay the UCI test windows through the live service and compare predictions with the offline ones. This checks that timestamp interpolation and feature extraction give the same inputs the model was trained on. It is the most important correctness test missing.

## 2. Serving performance

5. **Profile before optimising.** Use `py-spy` or `cProfile` on a saturated run to find where the worker time goes.
6. **Fix the O(n) work per sample in `SlidingWindow`.** `append` rebuilds the list of timestamps on every insert and trim. Keep a separate sorted key list, or use a preallocated numpy ring buffer with a timestamp array.
7. **Configurable prediction stride.** Predict every N samples (for example 50% window overlap) instead of after every sample. This is where most of the batched-mode gain comes from, so make it explicit and measure accuracy against latency.
8. **Move CPU work off the event loop.** Try `run_in_executor` or a process pool for feature extraction and inference, and compare.
9. **Scale out.** Several uvicorn processes with sticky routing by `user_id`, or per-user buffers in Redis. Re-run the sweep and report scaling efficiency.
10. **Backpressure and limits.** Bounded queue returning 429 or 503 when full, evicting buffers of idle users (the `buffers` dict currently grows with every user ID), and rejecting NaN or out-of-range sensor values.

## 3. Product completeness

11. ~~**Return predictions.**~~ Done 2026-12-26: `/devices/{id}/latest` and `/history`. A live stream is still open.
12. **Health and versioning.** `/healthz`, plus the model version and git commit in `/metrics`.
13. **Observability.** Export Prometheus metrics, add structured JSON logs, and optionally a small Grafana dashboard. A screenshot under load makes a strong README image.
14. **Small demo.** A page or script that streams a recorded session and shows the predicted activity changing live. A short GIF in the README is worth more than another table.

## 4. Modelling

15. ~~**Subject-wise cross-validation**~~ Done 2026-12-26: people and phone models held out together ([results](docs/results/models.md)).
16. **Address sitting vs standing.** Try gravity-direction and tilt-angle features from the low-pass accelerometer, and frequency-domain features. Report whether the confusion actually drops, using the EDA feature-separation numbers as the baseline.
17. ~~**Compare against a small 1D-CNN**~~ Done 2026-12-26, with five other models ([results](docs/results/models.md)). Size and latency still open.
18. **Calibrate confidence** (temperature scaling) and add an "uncertain" output below a threshold, since the service already returns a confidence.
19. **Quantization trade-off.** Report int8 accuracy and latency deltas per class, and check whether int8 helps for a model this small.

## 5. Engineering hygiene

20. **CI:** GitHub Actions running lint, `tests/`, and `docker build` on every push.
21. **Reproducibility:** a `Makefile` (`make data`, `make train`, `make bench`, `make loadtest`), pinned dependency versions or a lockfile, and a script that downloads the UCI dataset.
22. **Docker:** non-root user, `HEALTHCHECK`, pinned base image, a compose file that runs the service and the load test together, and publishing the image to GHCR.
23. **Results archive:** commit the result JSON files and plots under `docs/results/` with the date and machine spec, so every number in the README is checkable.
24. **Type hints and `ruff`/`black`** across the modules, and a `LICENSE`.

## Suggested order

1 to 4 first (they settle the open claims), then 11 and 14 (the project becomes demonstrable), then 20 to 23, then performance and modelling items as time allows.
