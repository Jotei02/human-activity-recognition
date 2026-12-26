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
9. ~~**Scale out.**~~ Built 2026-12-26 as the [pipeline](docs/results/pipeline.md): workers share the devices through the log. How throughput grows with more workers is not measured.
10. **Backpressure and limits.** Done in the pipeline (503 when the broker falls behind, idle phones forgotten, NaN refused). The single server's queue is still unbounded.

## 3. Product completeness

11. ~~**Return predictions.**~~ Done 2026-12-26: `/devices/{id}/latest` and `/history`. The pipeline also has a live stream (WebSocket).
12. ~~**Health and versioning.**~~ Done 2026-12-26: `/healthz`, and each answer names its model version.
13. **Observability.** Prometheus and Grafana are in the pipeline. Open: alerts, structured logs, and a screenshot for the README.
14. **Small demo.** Built 2026-12-26 as the phone page (`web/`), with a recording for computers. Published, and tried on one Android phone. Open: more phones, an iPhone, and a GIF.

## 4. Modelling

15. ~~**Subject-wise cross-validation**~~ Done 2026-12-26: people and phone models held out together ([results](docs/results/models.md)).
16. **Address sitting vs standing.** Try gravity-direction and tilt-angle features from the low-pass accelerometer, and frequency-domain features. Report whether the confusion actually drops, using the EDA feature-separation numbers as the baseline.
17. ~~**Compare against a small 1D-CNN**~~ Done 2026-12-26, with five other models ([results](docs/results/models.md)). Size and latency still open.
18. **Calibrate confidence** (temperature scaling) and add an "uncertain" output below a threshold, since the service already returns a confidence.
19. **Quantization trade-off.** Report int8 accuracy and latency deltas per class, and check whether int8 helps for a model this small.

- **A "none of these" answer.** On a real phone, handling it showed as cycling, sometimes marked sure. Training on the time between activities was tried on 2026-12-26 and cost too much accuracy ([decision 14](docs/decisions.md#14-no-none-of-these-answer-for-now)). Open: recordings of phones being handled, or waiting a few seconds before showing a new activity.

- **The five extra models on a real phone.** Time them, and check battery use, before putting them on the public page ([decision 15](docs/decisions.md#15-ask-for-a-second-opinion-when-the-phone-is-unsure-design-d)).

## 5. Engineering hygiene

20. **CI:** tests, both Docker builds and a crash test are set up in GitHub Actions, but have not run there yet. Linting is open.
21. **Reproducibility:** a `Makefile` (`make data`, `make train`, `make bench`, `make loadtest`), pinned dependency versions or a lockfile, and a script that downloads the UCI dataset.
22. **Docker:** the pipeline has a compose file, health checks and a non-root user. Open: the same for the single server's image, images pinned by digest, and publishing them.
23. **Results archive:** commit the result JSON files and plots under `docs/results/` with the date and machine spec, so every number in the README is checkable.
24. **Type hints and `ruff`/`black`** across the modules, and a `LICENSE`.

## Suggested order

1 to 4 first (they settle the open claims), then 11 and 14 (the project becomes demonstrable), then 20 to 23, then performance and modelling items as time allows.
