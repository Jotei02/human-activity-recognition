# Real-time Human Activity Recognition service

Tells what a person is doing (walking, going up or down stairs, sitting, standing, cycling) from their phone's motion sensors, live, for many phones at once. Built with FastAPI, ONNX Runtime, Redpanda (Kafka), Postgres and Grafana.

The first version scored 0.80 on its own lab test data and 0.12 on recordings from other phones. (On the five activities both datasets share, the fair comparison is 0.76 against 0.12.) This version was built around the reasons for that: phones worn at another angle, late data, wrong clocks. Every change is in the [decision log](docs/decisions.md).

**[Try it on your phone](https://jotei02-activity-on-your-phone.static.hf.space)**: the model runs in the browser and nothing is sent. On a computer, play the recording.

<img src="docs/demo.gif" width="320" alt="The phone page playing a recording: the current activity in large text, and a timeline of the last 60 seconds comparing the model's answers with what the person was really doing.">

*A public recording the model never trained on, at twice normal speed, mistakes included. Filled: sure. Hollow: not sure. Line: what the person was really doing.*

The story behind it: [My activity model worked in the lab. On other phones it scored 0.12.](docs/article.md)

## Four designs, same phone model

| | Single server | Pipeline | Phone | Phone + second opinion |
|---|---:|---:|---:|---:|
| Macro-F1 on 30 new people | 0.82 | 0.82 | 0.82 | **0.85** |
| Sent per hour of use | 11 MB | 11 MB | **10 KB** | 10 KB, or 1.5 MB with a server |
| When the server crashes | loses recent predictions | loses nothing | keeps answering | keeps answering |

**My choice: run the model on the phone**, and use a server only when the raw data itself is needed. [Why, and what I would remove](docs/design.md).

**The two servers.** The server side is built twice, to measure what a crash-proof system costs compared with a simple one:

| | Single server | Pipeline |
|---|---:|---:|
| Predictions lost when it crashes (of 2,280) | 840–1,440 | **0** |
| Longest pause a phone sees after a crash | 3.0 s | 2.5–7.2 s, by which part crashed |
| Processor use for 200 phones | **0.31–0.34 core** | 0.51–0.53 core |
| Data sent → prediction stored (99% within) | **4–6 ms** | 65–66 ms |
| Parts to run | **1** | 4, plus dashboards |

**Choose the single server** when a restart may forget recent history. **Choose the pipeline** when nothing may be lost: it costs about 60% more processor time and three more parts. It does not recover faster. [How this was measured](docs/results/pipeline.md).

**The phone** runs the model in a web page. It sends about 10 KB an hour (only changes of activity) instead of 11 MB of sensor data, or nothing at all. It gave the server's label on all 2,445 windows tested. Choose it when motion data should stay on the phone. On a first real phone it recognised all five activities tried, with false "cycling" for a few seconds between them. [Details](docs/decisions.md#13-run-the-model-on-the-phone).

**The second opinion** comes from five more models, used only when the phone is unsure (a quarter of its answers). Macro-F1 rises by 0.033 [0.017, 0.049]. A server gives the same gain as running the five in the browser, but gets 1.5 MB of motion data an hour, so the browser is the better place. That is provisional: their speed on a real phone is only estimated, and the gain nearly vanishes when the phone is worn at another angle. [Details](docs/results/second_opinion.md).

## Try it

```bash
docker compose up --build --wait        # needs about 2 GB of memory

pip install -r requirements-serve.txt aiohttp
python -m pipeline.kill_test --design b --compose --synthetic --settle 10      # kill a worker, then count what was lost
```

Phone page: http://localhost:8000/phone/ (on a computer, press "Play a recording"; add `?send` to report activity changes, `?ask` to get second opinions from the server). API: http://localhost:8000/docs. Dashboards: http://localhost:3000. Stop it with `docker compose down` (add `-v` to delete the data too).

## Architecture

**The pipeline.** A crash loses nothing because a worker saves its windows together with its position in the log, and repeats are dropped by the table's primary key.

```mermaid
flowchart LR
    P[Phones] -->|"about 1 s of samples;<br/>sent again if not confirmed"| G[Gateway]
    G -->|one device,<br/>always one partition| L[(Redpanda<br/>log)]
    L --> W1[Worker]
    L --> W2[Worker]
    W1 & W2 -->|"predictions, and every 15 s<br/>windows + log position"| D[(Postgres)]
    D --> G2["Gateway: latest,<br/>history, live stream"]
    G & W1 & W2 -.-> M[Prometheus<br/>and Grafana]
```

**The single server:**

```mermaid
flowchart LR
    P1[Phone / user 1] -->|"POST /ingest, 1 sample<br/>or /ingest_batch, ~1 s of samples"| API
    P2[Phone / user 2] -->|same| API
    PN[Phone / user N] -->|same| API
    API[FastAPI<br/>/ingest, /ingest_batch] -->|enqueue| Q[(asyncio.Queue)]
    Q --> W[4 async workers]
    W --> B[Per-device EventTimeWindow<br/>sensor time, 2.56 s every 1 s]
    B -->|resample to 128 x 6<br/>wait if gap > 0.2 s| F[159 features that ignore<br/>the phone's angle]
    F --> O[ONNX Runtime<br/>XGBoost]
    O --> L[(recent predictions<br/>in memory)]
    L -->|average of last 3 s| R[GET /devices/id/latest<br/>and /history]
    W -.-> M[MetricsCollector]
    M --> ME[GET /metrics<br/>p50/p95/p99, queue depth,<br/>worker busy time]
```

Both endpoints only validate and enqueue, so request handling never waits on inference. Workers pull items, update that user's buffer, and run inference on every window the new data completes. `/ingest` takes one sample per request; `/ingest_batch` takes a block of samples with their capture timestamps.

## Results

### Model accuracy

Macro-F1 (1.0 is perfect) on people the model has never seen:

| Tested on | First version | **Current model** |
|---|---:|---:|
| HHAR phones, new people and a new phone model | 0.12 (5 activities) | **0.80** [0.76, 0.84] |
| The same, averaging the last three answers as the service does | – | **0.82** [0.77, 0.86] |
| UCI HAR, a dataset the current model never trained on (5 activities) | 0.76 (trained on UCI) | **0.81** [0.77, 0.85] |

- **It says when it is unsure.** On HHAR, the 20% of answers marked `uncertain` are right 56% of the time, the rest 90%.
- **Weakest at** telling sitting from standing, and stairs up from stairs down.
- **A random split of the same data would have claimed 0.99**, because each person's steps would be in both training and test data.
- HHAR scores come from nine folds that hold out people and a phone model together; the shipped model is then trained on all of it. The two versions' UCI scores are not on the same people: 9 test people for the first, all 30 for the current one.

How it was chosen from eight models: [model comparison](docs/results/models.md), [window size](docs/results/window_sizes.md). Scores: [model.json](model/hhar/model.json), [UCI](docs/results/new_model_on_uci.json).

### The first version's model (v1)

Kept so the earlier numbers can be checked. The test set is the UCI held-out subjects, so these numbers are across unseen people.

<!-- EVAL:START -->
| Class | MLP F1 | XGBoost F1 | Both models wrong |
|---|---:|---:|---:|
| WALKING | 0.7088 | 0.6409 | 123/496 (24.8%) |
| WALKING_UPSTAIRS | 0.6899 | 0.6709 | 93/471 (19.8%) |
| WALKING_DOWNSTAIRS | 0.7319 | 0.7294 | 80/420 (19.1%) |
| SITTING | 0.8146 | 0.861 | 65/491 (13.2%) |
| STANDING | 0.8679 | 0.8795 | 32/532 (6.0%) |
| LAYING | 0.9742 | 1.0 | 0/537 (0.0%) |
| **Overall** | acc 0.8025, macro-F1 0.7979 | acc 0.8035, macro-F1 0.797 | 13.34% of test windows |
<!-- EVAL:END -->

Confusion matrices (counts annotated, colour = row-normalised recall):

![Confusion matrices](docs/confusion_matrices.png)

### Runtime benchmark

Single-sample (batch size 1) inference, CPU, to mimic streaming. Each runtime is warmed up, then timed over 2000 calls. Macro-F1 is computed on the full test set with that same runtime.

<!-- BENCH:START -->
| Runtime | Size (KB) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (/s) | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| MLP, PyTorch | 77.2 | 0.0447 | 0.073 | 0.1458 | 20208.8 | 0.7979 |
| MLP, ONNX fp32 | 75.9 | 0.0096 | 0.0117 | 0.0167 | 85416.7 | 0.7979 |
| MLP, ONNX int8 (dynamic PTQ) | 22.7 | 0.0145 | 0.0172 | 0.0339 | 45444.6 | 0.7978 |
| XGBoost, native | 3510.7 | 0.5186 | 0.727 | 0.9222 | 1845.7 | 0.797 |
| XGBoost, ONNX | 1542.3 | 0.0272 | 0.0363 | 0.0517 | 35455.1 | 0.797 |
<!-- BENCH:END -->

### Load test

**The current service** keeps 800 simulated phones at 50 Hz on one core, using 69% of it, with an end-to-end p99 of 2–3 ms ([data](docs/results/model_capacity.json), `python scripts/model_capacity.py`). At 400 phones the current model takes 40–46% of the core, against 31–33% for the first one.

**The table below was measured with v1**, which had the whole CPU (`MODEL=uci_v1 BUFFER=server_clock` gives the same setup).

N simulated phones each produce 50 samples/s for 60 s against one server process. Every row uses a fresh server, so the counters never mix between runs. There are two kinds of row:

- **1 (per-sample):** one `POST /ingest` per sample, and a prediction after every sample.
- **50 (infer per batch):** one `POST /ingest_batch` per second per phone, and one prediction per request. This makes 50x fewer predictions than the per-sample mode, so compare the two on samples/s, not on work done.

Columns: **Rate/user** is the samples actually delivered per user per second (50 means the server kept up). **Windows/s** is predictions made per second. **Inference** is the ONNX call alone. **End-to-end** is enqueue to prediction finished, on the server: queue wait, windowing, interpolation, features and ONNX. It does not include the up to one second a phone spends collecting a batch. **Worker busy (sum)** is the share of the single event loop spent in worker code; the rest is HTTP handling and other event-loop work. **Drop rate** is the share of windows rejected because of a timestamp gap larger than 0.2 s.

<!-- LOAD:START -->
| Mode (samples/req) | Users | Rate/user | Samples/s | Req/s | Windows/s | Inference p99 (ms) | End-to-end p50 / p99 (ms) | Max queue | Worker busy (sum) | Drop rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 (per-sample) | 40 | 39.98 Hz | 1599.4 | 1599.4 | 1514.2 | 0.468 | 7.079 / 16.29 | 25 | 0.682 | 0.0 |
| 1 (per-sample) | 60 | 29.8 Hz | 1787.9 | 1787.9 | 1643.6 | 0.434 | 9.313 / 19.601 | 34 | 0.672 | 0.0102 |
| 1 (per-sample) | 80 | 23.09 Hz | 1847.0 | 1847.0 | 1677.1 | 0.499 | 12.756 / 29.699 | 50 | 0.662 | 0.0 |
| 1 (per-sample) | 100 | 19.23 Hz | 1923.4 | 1923.5 | 1713.3 | 0.477 | 15.27 / 31.447 | 63 | 0.652 | 0.0 |
| 50 (infer per batch) | 40 | 50.0 Hz | 2000.0 | 40.0 | 38.7 | 1.136 | 2.012 / 3.417 | 0 | 0.06 | 0.0 |
| 50 (infer per batch) | 200 | 50.0 Hz | 10000.0 | 200.0 | 193.3 | 1.16 | 1.593 / 3.09 | 0 | 0.247 | 0.0 |
| 50 (infer per batch) | 400 | 50.0 Hz | 20000.0 | 400.0 | 386.7 | 0.829 | 1.025 / 4.317 | 6 | 0.331 | 0.0 |
| 50 (infer per batch) | 800 | 50.0 Hz | 40000.0 | 800.0 | 773.3 | 0.553 | 1.025 / 20.637 | 22 | 0.488 | 0.0 |
| 50 (infer per batch) | 1600 | 31.85 Hz | 50965.1 | 1019.3 | 925.8 | 0.579 | 74.486 / 245.837 | 306 | 0.552 | 0.0152 |
<!-- LOAD:END -->

**Findings**

- **Single-sample mode** does not quite hold 50 Hz even at 40 users (39.98 Hz, 1,599 req/s, p99 16.3 ms end-to-end, 0 dropped windows). Beyond that the aggregate rate stays near 1,800–1,900 req/s on one process, so more users only lower each user's rate (29.8 Hz at 60, 23.1 Hz at 80, 19.2 Hz at 100). At 60 users 1.0% of windows were rejected for timestamp gaps; at 80 and 100 users none were.
- **Batched mode** holds 50 Hz up to 800 users (40,000 samples/s, 800 req/s) with 0 dropped windows. End-to-end p99 is 3.1–4.3 ms up to 400 users and 20.6 ms at 800; inference p99 stays at or below 1.2 ms. At 1,600 users each user gets 31.9 Hz (about 51,000 samples/s in total), p99 is 246 ms, the queue reaches 306 and 1.5% of windows are rejected, so the ceiling lies between 800 and 1,600 users.
- **Caveat:** earlier runs of batched mode showed 3.8–4.9% dropped windows at 40–800 users; this run shows none. A 1 s pause in the load generator reproduces the same gap without any data being lost, and that flaw is now fixed ([details](docs/results/README.md)). Absolute capacity also varies between runs: an earlier run held single-sample mode to 40 users (p99 7.7 ms) and saturated near 3,000 req/s, versus about 1,900 req/s here. Compare rows within one table, and treat p99 values as indicative.
- **Train/serve parity:** replaying the UCI test windows through the serving path gives 99.46% label agreement with offline inference (accuracy 0.7954 vs 0.7950).

Test machine: Intel Core i5-13420H, 6 cores, 24 GB RAM, Ubuntu 24.04 on WSL2, Python 3.12.

### Why sitting and standing get confused

![Feature distributions by class](docs/eda_features.png)

Sitting and standing are separated mostly by the accelerometer mean, which reflects phone tilt (mean_ay d=2.04, mean_az 0.98). The other features, including the motion-energy ones, barely differ (d below 0.7, mostly below 0.35), so a model on these 13 features has little else to tell them apart.

![Raw signals per class](docs/eda_signals.png)

## Design choices

Every change since v1, with its evidence and cost, is in the [decision log](docs/decisions.md).

**Windows follow the sensor's clock.** Real phones and watches deliver late, resend data and have wrong clocks ([what that looks like](docs/results/hhar.md)). `EventTimeWindow` never compares a device's time with the server's. Each window is predicted once, as soon as its data is complete, and a gap does not hold up newer windows. In replays of real recordings with a 30 s outage it produced every window, where the original buffer produced 69–77% ([comparison](docs/results/late_data.md)). The original stays available as `BUFFER=server_clock`; the load tests above were run with it.

**The original window: time-aware, but on the server's clock.** Phone sensors do not deliver exactly 50 samples per second: packets arrive late, out of order, or not at all. A "last 128 samples" ring buffer would silently stretch or compress the signal in those cases and feed the model something it never saw in training. `SlidingWindow` instead stores `(timestamp, sample)` pairs sorted by time, takes the most recent 2.56 s, and linearly interpolates onto 128 evenly spaced points, which matches how the UCI windows were built. If any gap inside the window exceeds 0.2 s the window is rejected and counted as dropped, because interpolating across a hole would invent data. The drop rate and the largest rejecting gap are exposed in `/metrics`.

**ONNX Runtime for serving.** Training happens in PyTorch (MLP) and XGBoost, but the service only needs forward passes. Exporting to ONNX removes the PyTorch dependency from the serving image, gives one runtime for both model families, and allows int8 quantization. Whether it is actually faster here is an empirical question, so the benchmark table compares PyTorch, ONNX fp32 and ONNX int8 on latency, size and F1 rather than assuming. For a model this small, per-call overhead matters more than arithmetic, so differences may be modest.

**Features that ignore the phone's angle.** The first model's 13 features (mean and spread per axis) mostly recorded how the phone was tilted. The current 159 describe rhythm, shape and movement along and across gravity, so turning the phone does not change them. They matched the best neural network on phones worn as recorded, and it fell from 0.79 to 0.19 when the phones were turned ([decision log](docs/decisions.md), entry 8).

**Batched ingestion.** A phone can send about a second of samples in one request (`/ingest_batch`) instead of 50 separate ones. `SlidingWindow.append_many` merges a batch with one sort and one trim, and the default mode makes one prediction per batch. Equivalence with repeated `append` (out-of-order and duplicate timestamps included) is covered in `tests/test_buffer.py`. In the load tests this sustained 40,000 samples/s (800 users) versus about 1,900 samples/s for single-sample mode, at the cost of up to a second of added staleness per prediction and 50x fewer predictions. Fewer requests and fewer predictions contribute about equally to the gain ([measurement](docs/results/README.md)). `INFER_MODE=per_sample` on the server runs one prediction per sample in a batch, for that comparison.

**Two ways to keep state.** The single server keeps each phone's window in its own memory, so it runs as one process, and its four workers are coroutines on one event loop, not parallel threads. (That is why the load-test table reports summed busy time.) The pipeline moves that state into snapshots tied to a position in the log, so workers can crash, restart and share the phones between them ([decision log](docs/decisions.md), entry 12).

**Warm-up and a monotonic clock.** The service runs a few dummy predictions at startup, because the first ONNX Runtime calls are several times slower than steady state and would otherwise land in the p99 of short runs. All durations in the metrics use a monotonic clock: with the wall clock, a system clock adjustment produced a negative worker-busy value during testing (covered by `tests/test_metrics.py`).

## Reproducing

**1. Get the data** (not committed). Download UCI HAR from the link at the top and unzip it so that `data/raw/UCI HAR Dataset/train/` and `.../test/` exist. If the download is a zip inside a zip, unzip both.

**2. One command, from a fresh virtualenv to a filled-in README:**

```bash
bash scripts/run_all.sh                    # add --with-loadtest to also run the ~12 min load sweep
```

It creates `.venv`, installs `requirements.txt`, runs the tests, builds `data/processed/` if it is missing, trains both models, evaluates, benchmarks, makes the EDA plots, and fills the README tables. `--dry-run` prints the commands without running them. Note that `--with-loadtest` replaces the load table in this README, so update the Findings text to match.

**Or step by step:**

```bash
pip install -r requirements.txt

python scripts/prepare_data.py --uci "data/raw/UCI HAR Dataset"    # raw -> data/processed/*.npy
python train_mlp.py
python train_xgboost.py
python evaluate.py
python benchmark.py
python eda.py --uci "data/raw/UCI HAR Dataset" --split train      # plots -> docs/

# Serve (for manual use)
uvicorn inference.api.main:app --port 8000

# Load test sweep. Each config is USERS:BATCH[:INFER_MODE] and gets a fresh server.
python scripts/sweep.py 40:1 60:1 80:1 100:1 \
                        40:50 200:50 400:50 800:50 1600:50 \
                        --stream data/processed/train_stream.npy --duration 60

python scripts/fill_readme.py          # put the result files' numbers into this README

# Tests
python -m pytest tests -q      # needs pytest

python tests/parity_test.py --uci "data/raw/UCI HAR Dataset"
```

A single manual run against an already-running server is also possible: `python load_test.py --users 20 --batch-size 50`. Restart the server between runs, because `/metrics` counters are cumulative.

Server settings (environment variables): `MODEL` (`hhar`, or `uci_v1` for the first version's), `BUFFER` (`event_time` or `server_clock`), `STRIDE_S` (seconds between predictions, default 1), `LATENESS_S` (how late data may arrive, default 60), `NUM_WORKERS` (default 4), `METRICS_WINDOW` (latency samples kept for percentiles, default 500), `INFER_MODE` (`per_batch` or `per_sample`, for `server_clock` only), `DEBUG_GAPS=1` (print where a user's timestamp stream has a hole).

### Docker, single server

```bash
docker build -t har-service .
docker run --rm -p 8000:8000 har-service

curl localhost:8000/metrics
```

The image contains only the serving code and `model/hhar/`.

## Layout

```
inference/api/     FastAPI app, queue, workers
pipeline/          gateway, workers, storage, crash test and cost comparison; started by compose.yaml
web/               the phone page: plain HTML and JavaScript, no libraries
utils/             windows, features, models, recent predictions, metrics
training/          model comparison, window sizes, and the model that ships (final.py)
replay/            real HHAR recordings, device faults, and a check of the live service
kaggle_runs/       runs the training on Kaggle CPUs
docs/article.md    the story of the project, for readers new to it
docs/design.md     the four designs compared, and which to choose
docs/decisions.md  what was decided, why, and what it cost
train_mlp.py       v1: MLP training + ONNX export
train_xgboost.py   v1: XGBoost training + ONNX export
evaluate.py        v1: per-class metrics, confusion matrices, model disagreement
benchmark.py       runtime comparison (PyTorch / ONNX fp32 / int8 / XGBoost)
load_test.py       multi-user load generator (single-sample and batched)
scripts/run_all.sh   one command: fresh venv -> train -> evaluate -> benchmark -> plots -> README
scripts/prepare_data.py  raw UCI files -> features and replay stream in data/processed/
scripts/sweep.py   runs a list of load-test configs, fresh server per config
scripts/fill_readme.py   fills the README tables from the JSON results
scripts/bottleneck.py    HTTP cost vs prediction cost, with CPU time per process
tests/             buffer, metrics clock, load generator timing, real-phone behaviour
parity_test.py     train/serve parity check (needs data/raw and trained model)
eda.py             three EDA plots
FUTURE_WORK.md     prioritised improvements
```

## Known issues and future work

- **The single server loses its state on restart.** The pipeline does not.
- **The pipeline is set up for a laptop.** One broker and one database on one disk, no login, no encryption, no alerts.
- **Scaling and polish.** See [FUTURE_WORK.md](FUTURE_WORK.md) for the full prioritised list.

## Limitations

- **Only waist-worn phones have been tested.** Turning the phone was simulated by rotating recordings. A pocket or a hand also changes the movement itself, and that is untested.
- HHAR has nine people and phones released in 2012. It has no "lying down", so the model cannot answer that.
- Smartwatches are not supported: models trained on phones do badly on them.
- The phone page has been tried by one person on one Android phone, held at the waist, and never on an iPhone. It has no "none of these" answer, so handling the phone can show as cycling. Between activities the model is wrong and sure about two thirds of the time; two fixes were tried and [cost too much accuracy](docs/decisions.md#14-no-none-of-these-answer-for-now). Browsers stop the sensors when the page is hidden.
- The crash tests kill processes; they do not cut the power or lose a disk.
- The single server keeps only the last 600 predictions per device, in memory.
- Load-test numbers come from one machine with client and server co-located, and from synthetic replay of recorded data with ideal 50 Hz timing. Real phones add jitter, bursts and dropped packets, which this does not model.
- The test machine's clock ran 3.4% slow when checked on 2026-12-26, so timings here may be about that much too short.
- Latency percentiles come from a rolling in-memory window, not a time-series store. In batched mode there are far fewer predictions per run, so each percentile rests on fewer samples.
- End-to-end latency is server-side. For batched requests it excludes up to a second the phone spent collecting the batch.
