# Decision log

What changed in this project, why, and what it cost. Newest last. Each entry links to its evidence. An entry is not
rewritten when it turns out wrong: a later one replaces it and says so.

| # | Decision | Status |
| --- | --- | --- |
| 1 | [Load generator uses the sensor's schedule](#1-load-generator-uses-the-sensors-schedule) | Decided |
| 2 | [One prediction per second, not per sample](#2-one-prediction-per-second-not-per-sample) | Decided |
| 3 | [Windows follow the sensor's clock](#3-windows-follow-the-sensors-clock) | Decided |
| 4 | [Predictions can be read back, and are smoothed](#4-predictions-can-be-read-back-and-are-smoothed) | Decided; storage is temporary |
| 5 | [Test on real phones, not only UCI](#5-test-on-real-phones-not-only-uci) | Decided |
| 6 | [Hold out the person and the phone together](#6-hold-out-the-person-and-the-phone-together) | Decided |
| 7 | [Test phones at any angle](#7-test-phones-at-any-angle) | Decided |
| 8 | [Better features instead of a neural network](#8-better-features-instead-of-a-neural-network) | Decided; not in the service yet |
| 9 | [Window size](#9-window-size) | Decided; not in the service yet |
| 10 | [Phones only, no watches](#10-phones-only-no-watches) | Decided |

## 1. Load generator uses the sensor's schedule
*2026-12-26*
- **Problem:** batched load tests sometimes dropped 4–5% of windows, with no known cause.
- **Found:** samples were stamped when they were *sent*. Freezing the generator for 1 s made a false 1 s hole and dropped
  7.4% of windows; with schedule-based stamps it dropped none.
- **Decision:** stamp samples on the sensor's schedule. Batches that are really lost are still caught (4.5% either way).
- **Not proven:** that the original runs hit such a pause. Their logs are gone.
- **Evidence:** [results](results/README.md)

## 2. One prediction per second, not per sample
*2026-12-26*
- **Problem:** was the server limited by HTTP or by predictions?
- **Found:** both, about equally. Batching requests saves about 196 µs per sample, and predicting once per batch about 232 µs.
- **Decision:** phones send batches, and the server predicts once per second of sensor time (`STRIDE_S`).
- **Cost:** an answer can be up to a second older.
- **Evidence:** [results](results/README.md)

## 3. Windows follow the sensor's clock
*2026-12-26. Replaces the original `SlidingWindow`, kept as `BUFFER=server_clock` for comparison.*
- **Problem:** the original buffer dropped samples more than 10 s older than the *server's* clock. Real watches deliver
  after pauses of 12–50 s, and device clocks can be minutes off.
- **Decision:** `EventTimeWindow` orders data by the device's own clock, predicts each window once, and restarts when a
  device's clock really changes.
- **Result:** windows produced, old → new: 30 s offline 69–77% → 100%; clock 60 s slow 0% → 100%; one impossible timestamp
  18% → 100%.
- **Cost:** up to 60 s of history per device. No measurable extra server time (28–30 µs per sample for both).
- **Known limit:** after 90 s offline, with the newest data sent first, 2% of windows are lost.
- **Evidence:** [device timestamps](results/hhar.md), [old and new under faults](results/late_data.md)

## 4. Predictions can be read back, and are smoothed
*2026-12-26*
- **Problem:** predictions were counted but never returned.
- **Decision:** `/devices/{id}/latest` and `/history`. `activity` is the majority of the last three answers, so one odd
  window does not change what the user sees. Every prediction carries its model version.
- **Cost:** smoothing delays a real change. Entry 9 measures the lag of the window alone; smoothing adds about a second.
- **Known limit:** kept in memory and lost on restart. The pipeline design will add storage.

## 5. Test on real phones, not only UCI
*2026-12-26*
- **Problem:** UCI is lab data, with every phone worn the same way.
- **Found:** the shipped model scores 0.76 macro-F1 on UCI's test set and **0.12** on HHAR's phones, over the five
  activities they share. It mostly answers "laying". Turning the axes by the best right-angle rotation, chosen with the
  labels, gives 0.55, so much of the drop is the phone's angle.
- **Decision:** train and test on HHAR. The shipped model stays in place only until its replacement is ready.
- **Evidence:** [data](results/old_model_on_hhar.json)

## 6. Hold out the person and the phone together
*2026-12-26*
- **Problem:** in HHAR each person wore all the phones at once, so holding out only a phone leaves the same steps in
  training. Neighbouring windows also overlap by about 61%, so a random split leaks.
- **Decision:** nine folds, each holding out three people and one phone model. Scores are per person, and intervals
  resample people, not windows.
- **Result:** a random split gives six of the eight models 0.98 or more. On new people and phones they score 0.67–0.79.
- **Limit:** nine people, so the intervals are wide.
- **Evidence:** [model comparison](results/models.md)

## 7. Test phones at any angle
*2026-12-26. Added after seeing the first comparison.*
- **Problem:** HHAR's phones were all worn in the same position, so its recordings cannot show the failure in entry 5.
- **Decision:** also score every model with each test window turned to a random angle.
- **Result:** it reversed the choice. The CNN led the first comparison, then fell from 0.79 to 0.19.
- **Limit:** the turning is calculated. A loose pocket or a hand also changes the movement itself.
- **Evidence:** [model comparison](results/models.md)

## 8. Better features instead of a neural network
*2026-12-26. Confirmed after entry 9; not in the service yet.*
- **Problem:** the service's 13 features (mean and spread per axis, one overall size) hold nothing about rhythm, and the
  means mostly record the phone's tilt. Comparing networks only with these was unfair to feature-based models.
- **Options:** macro-F1 on a new person and phone, then with phones turned:

| Option | As worn | Turned | |
| --- | --- | --- | --- |
| **XGBoost, 159 angle-free features** | 0.79 | 0.79 | Chosen |
| XGBoost, all 354 features | 0.79 | 0.52 | Relies on the angle |
| CNN | 0.79 | 0.19 | Relies on the angle |
| CNN + GRU | 0.74 | 0.17 | Relies on the angle |
| CNN using gravity direction | 0.73 | 0.73 | Weaker, mostly on sitting and standing |
| CNN trained on turned windows | 0.71 | 0.68 | Weaker |
| 13 features, small network | 0.68 | 0.22 | The service's current features |
| 13 features, XGBoost | 0.67 | 0.36 | The service's current features |

- **Also in its favour:** the lowest calibration error as worn (0.07; the CNN has 0.13), which matters if uncertain
  windows are sent to a server.
- **Cost:** weaker than the CNN on stairs (0.72 up and 0.75 down, against 0.87 and 0.83). The features must be rewritten
  for the browser and tested against the Python version, where a network would be one file.
- **Limit:** no model was tuned.
- **Evidence:** [model comparison](results/models.md)

## 9. Window size
*2026-12-26. Decided; averaging is not in the service yet.*
- **Problem:** 2.56 s was inherited from UCI and never tested. A longer window sees more steps, but keeps seeing the
  previous activity after a change.
- **Options:** the chosen model on a new person and phone, scored at the same 41,855 moments for every size. "Catches up" is
  when the share of right answers after a change first reaches 90% of its value at 10 s:

| Window | Macro-F1 | Catches up after |
| --- | --- | --- |
| 1.28 s | 0.750 | 1.5 s |
| 2.56 s | 0.782 | 2.5 s |
| 2.56 s, majority of the last three (the service today) | 0.802 | not measured |
| **2.56 s, average of the last three** | **0.809** | 3.5 s |
| 5.12 s | 0.822 | 5 s |
| 10.24 s | 0.843 | about 10 s |

- **Decision:** keep 2.56 s, and average the probabilities of the last three answers instead of taking a majority vote.
  Averaging is a small gain over voting (+0.007 [+0.004, +0.010]).
- **Why not longer:** 5.12 s is not reliably better than averaging (+0.013 [-0.008, +0.032]) and notices a change about
  1.5 s later. 10.24 s is the most accurate, but far too slow for a live display. It would suit a daily summary.
- **Limits:** the changes are made by joining two recordings from the same person and phone, so there is no natural transition. The
  averaged option was added when the results were in.
- **Evidence:** [all sizes and models](results/window_sizes.md)

## 10. Phones only, no watches
*2026-12-26*
- **Found:** models trained on phones score 0.13–0.47 on watches; the chosen one is the best, at 0.47.
- **Decision:** the service does not claim to support watches. Their recordings stay in the replay tests, because they
  have the hardest delivery delays.
- **Not tried:** training on watch data.
- **Evidence:** [model comparison](results/models.md)

## Mistakes worth remembering
- **The replay stream repeated itself (2026-12-26).** An old `train_stream.npy` on the development machine joined UCI
  windows without removing their 50% overlap, so every 1.28 s overlap was sent twice. `scripts/prepare_data.py` was already right, and the file was
  rebuilt with it. Timing and drop rates depend on timestamps rather than signal content, so the load tests are not expected to change;
  they were not rerun.
- **ONNX Runtime ignored the CPU limit (2026-12-26).** Its threads did not respect pinning, which can distort per-core measurements. It is now
  set to one thread in the service.

## Adding an entry
Add it in the same commit as the change: the problem, the options tried, the decision, what it cost, its limits, and a link
to the evidence. Mark it Open, Provisional or Decided.
