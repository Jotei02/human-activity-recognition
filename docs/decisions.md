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
| 8 | [Better features instead of a neural network](#8-better-features-instead-of-a-neural-network) | Decided |
| 9 | [Window size](#9-window-size) | Decided |
| 10 | [Phones only, no watches](#10-phones-only-no-watches) | Decided |
| 11 | [Ship the new model, and say when it is unsure](#11-ship-the-new-model-and-say-when-it-is-unsure) | Decided |
| 12 | [A pipeline that survives crashes](#12-a-pipeline-that-survives-crashes) | Decided |
| 13 | [Run the model on the phone](#13-run-the-model-on-the-phone) | Decided; not tried on an iPhone |
| 14 | [No "none of these" answer for now](#14-no-none-of-these-answer-for-now) | Decided |
| 15 | [Ask for a second opinion when the phone is unsure](#15-ask-for-a-second-opinion-when-the-phone-is-unsure-design-d) | Provisional |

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
- **Decision:** `/devices/{id}/latest` and `/history`. `activity` was the majority of the last three answers, so one odd
  window did not change what the user saw. Entry 9 replaced the vote with an average. Every prediction carries its model version.
- **Cost:** smoothing delays a real change. Entry 9 measures the lag of the window alone; smoothing adds about half a second.
- **Known limit:** kept in memory and lost on restart. The pipeline design will add storage.

## 5. Test on real phones, not only UCI
*2026-12-26*
- **Problem:** UCI is lab data, with every phone worn the same way.
- **Found:** the shipped model scores 0.76 macro-F1 on UCI's test set and **0.12** on HHAR's phones, over the five
  activities they share. It mostly answers "laying". Turning the axes by the best right-angle rotation, chosen with the
  labels, gives 0.55, so much of the drop is the phone's angle.
- **Decision:** train and test on HHAR. Entry 11 replaced the model.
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
*2026-12-26. Confirmed after entry 9.*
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
*2026-12-26*
- **Problem:** 2.56 s was inherited from UCI and never tested. A longer window sees more steps, but keeps seeing the
  previous activity after a change.
- **Options:** the chosen model on a new person and phone, scored at the same 41,855 moments for every size. "Catches up" is
  when the share of right answers after a change first reaches 90% of its value at 10 s:

| Window | Macro-F1 | Catches up after |
| --- | --- | --- |
| 1.28 s | 0.750 | 1.5 s |
| 2.56 s | 0.782 | 2.5 s |
| 2.56 s, majority of the last three (the service until then) | 0.802 | not measured |
| **2.56 s, average of the last three** | **0.809** | 3 s |
| 5.12 s | 0.822 | 5 s |
| 10.24 s | 0.843 | 9.5 s |

- **Decision:** keep 2.56 s, and average the probabilities of the last three answers instead of taking a majority vote.
  Averaging is a small gain over voting (+0.007 [+0.004, +0.010]).
- **Why not longer:** 5.12 s is not reliably better than averaging (+0.013 [-0.008, +0.032]) and notices a change about
  2 s later. 10.24 s is the most accurate, but far too slow for a live display. It would suit a daily summary.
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

## 11. Ship the new model, and say when it is unsure
*2026-12-26*
- **Recipe:** entry 8's features and XGBoost with 96 trees, the median over the nine folds. The fixed recipe was scored on those folds
  again (0.80 [0.76, 0.84]; 0.82 averaged), then trained on all nine people.
- **Uncertain answers:** `uncertain` is true below 0.69 confidence, set so that 20% of the averaged answers in the folds fall
  under it. Those are right 56% of the time, and the others 90%.
- **Outside test:** 0.81 [0.77, 0.85] macro-F1 on all 30 people in UCI HAR, which it never trained on. Nothing was changed
  after seeing it.
- **Live check:** 1,405 windows of real recordings, sent through the HTTP API, got the same label as in the training code.
- **Cost:** 0.55 ms per prediction against 0.23 ms for the first model, and 40–46% of a core for 400 phones against 31–33%. The service no
  longer needs scikit-learn.
- **Limits:** the number of trees and the 0.69 threshold come from the folds they are reported on, so those scores are slightly optimistic. No
  recordings from a pocket or hand have been tested.
- **Evidence:** [scores](../model/hhar/model.json), [UCI](results/new_model_on_uci.json), [live check](results/live_check.json),
  [load](results/model_capacity.json)

## 12. A pipeline that survives crashes
*2026-12-26. Replaces the in-memory storage of entry 4 in the pipeline. The single server keeps it.*
- **Problem:** the single server holds everything in memory. Killed mid-run, it loses its history and about three seconds of
  windows per phone, and it can only use one process.
- **Decision:** four parts. A gateway accepts data only once the log (Redpanda, which speaks Kafka's protocol) has stored it.
  Workers read the log, one device always in the same partition, keep the windows and predict. Postgres stores the results.
- **How a crash loses nothing:** every 15 s a worker saves its windows *together with* its position in the log, in one
  Postgres transaction. The next worker loads that and reads on from the same position. It makes the same windows again,
  and the primary key (device, clock epoch, window end) drops the ones already stored.
- **Options rejected:**
  - *Rewinding the log by a minute after a crash, with no snapshots.* Simpler, but which windows come out, and which clock
    epoch they belong to, depends on where reading starts, so repeats would not match what is stored.
  - *A separate topic for predictions, then a writer into Postgres.* One more part to run, and nothing else reads
    predictions yet. Worth adding when something does.
  - *Flink.* It provides this state handling ready-made. The state here is one small window per phone, so about 200 lines
    of Python do it. With joins, several stages or state too big for memory, Flink is the better choice.
  - *An idempotent producer.* It stopped for good after the broker lost data (see mistakes). Repeats are harmless here anyway.
- **Cost:** for 200 phones, 0.51–0.53 of a core against 0.31–0.34 for the single server, and predictions stored within 66 ms
  instead of 6 ms (99% of them). Four parts to run instead of one, and a killed worker's phones wait up to 6.4 s.
- **Limits:** one broker and one database on one disk, so losing the disk loses the data. The tests kill processes; they do not
  cut the power. No login and no encryption, so it listens on localhost only. The dashboards were checked, but no alerts are set.
- **Evidence:** [crash tests and cost](results/pipeline.md)

## 13. Run the model on the phone
*2026-12-26*
- **Problem:** both server designs need every phone's raw motion data, all day.
- **Decision:** a web page (`web/`) does the whole job in the browser: windows, features, model, averaging. By default it sends
  nothing. Opened from the pipeline's gateway with `?send`, it reports only changes of activity, once it is sure of them.
- **Running the model:** the plan was ONNX Runtime Web. Its WebAssembly file is 14.8 MB (3.8 MB compressed), for a model of 0.15 MB compressed. The
  model is only decision trees, so about 15 lines of JavaScript run it from a 0.19 MB file (0.12 MB compressed), with nothing from a third party. If the
  model became a neural network, ONNX Runtime Web would be the right choice again.
- **Risk:** the preprocessing now exists twice, in Python and JavaScript, and could drift apart. `tests/test_web.py` runs both on the same
  input. On 2,445 windows of real recordings every label was the same. One window's probabilities differed by 0.004, probably a value
  within rounding of a tree's threshold; the others by less than 0.0001.
- **Data sent:** about 10 KB an hour instead of 11 MB (readings as JSON at 50 Hz, without HTTP headers). Those recordings change activity more often
  than a normal day. A binary format would cut the 11 MB to about 2 MB.
- **Changes skip the log and the workers.** Nothing is left to compute, so the gateway writes them straight to Postgres. The phone keeps
  each one until it is confirmed, and the key (device, time) drops repeats. Tried with the database stopped and the page reloaded: nothing was lost.
- **iPhones report acceleration with the opposite sign** to Android. Uncorrected, turning along gravity would come out reversed. The page corrects it,
  based on the browser's source code; it has not been checked on an iPhone.
- **Cost:** the model can no longer be improved with the users' data, because it never arrives. A new model reaches a phone only when the page reloads.
- **Limits:** browsers stop the sensors when the page is hidden or the screen locks, so this shows the design and is not an all-day tracker.
  Battery use is not measured. The demo recording was fixed before seeing the model's answers; most of its walking is taken for stairs, marked "not sure".
- **First try on a real phone:** one person, a Redmi Note 11T 5G in Chrome, held flat against the waist: sitting, standing, walking, stairs up,
  stairs down. Each was recognised for most of its time. 59 readings a second, 2–27 ms per answer. This is a check that it works, not an
  accuracy score: it was read off five screenshots, and nobody timed the activities.
- **What went wrong there:** "cycling" appeared for a few seconds at a time, sometimes marked sure, though nobody cycled. It came mostly between
  activities, probably while the phone was being handled. The model has no answer for "none of these". Stairs down was the weakest.
- **Evidence:** [match and data sent](results/phone_page.json)

## 14. No "none of these" answer for now
*2026-12-26. Follows from the false "cycling" in entry 13.*
- **Problem:** the model must call everything one of six activities, including turning round or handling the phone.
- **Rule, fixed before the run:** replace the model only if wrong "sure" answers between activities at least halve, and macro-F1 on
  the six activities falls by at most 0.02.
- **Options tried**, on people and a phone model not in training (three seeds, averaged over 3 s). HHAR marks the time between activities as
  "null", which gave 8,022 windows. Each version's threshold was set so that it is sure about 80% of the real activities.

  | Version | Wrong and sure, between activities | Of these, "cycling" | Macro-F1, six activities | Real activity called "none" |
  |---|---|---|---|---|
  | Current model | 65% | 6.2% | 0.82 | – |
  | "None" as a seventh class | 42% | 1.7% | 0.75 | 13% |
  | A second model that decides activity or none | 36% | 0.9% | 0.69 | 23% |

- **Decision:** keep the current model. Neither version passes either half of the rule. (For the second model the threshold could not reach 80%:
  it was sure about 77%, which if anything makes its 36% look better.)
- **What it does show:** false "cycling" fell by more than two thirds in both. The price was hiding 13–23% of real activity.
- **Cost:** the known fault stays. Between activities the model is wrong and sure about two thirds of the time.
- **Limits:** "null" may contain some real activity, such as standing still, which would count against every version. Nine people, and none of
  them recorded handling a phone on purpose.
- **Next, if picked up again:** recordings of phones being handled, or showing a new activity only after it has lasted a few seconds. Neither is tested.
- **Evidence:** [comparison](results/none_of_these.json); repeat with `python -m kaggle_runs.launch none`

## 15. Ask for a second opinion when the phone is unsure (design D)
*2026-12-26. Provisional: built and measured; the time on a real phone is estimated.*
- **Problem:** the phone's least certain 20% of answers are right only 58% of the time. Would a server do better on those?
- **Rule, fixed before the run:** sending at most 20% of answers, macro-F1 must rise by at least 0.02 with an interval above zero; it must not get
  worse when every window is turned to a random angle; and it must beat a rival that needs no server, the phone looking back over 10.24 s.
- **Tested** on saved predictions for people and a phone model not in training. Five server options were compared; the option was picked for
  each person from the other eight. The average of six models, the phone's own included, was picked every time.

  | | Change in macro-F1 (phone alone: 0.82) |
  |---|---|
  | Phone and server, as worn | +0.052 [0.039, 0.068] |
  | Phone and server, turned to random angles | +0.009 [-0.003, 0.021] |
  | Phone and server against the phone looking back, on the 41,855 answers with 10 s of data | +0.020 [0.001, 0.038] |

- **Result:** all three parts pass, the last one barely. On the unsure answers the six are right 83% of the time.
- **Limits:** everyone in HHAR wore the phone the same way round, and most of the gain is gone when the angle changes.
- **Cost:** the raw data for those answers is about 35% of everything recorded, because each answer needs 4.56 s.
- **The server may not be needed for this:** the extra models look small enough to run on the phone. Not measured yet.
- **Next test, rule also fixed in advance:** the same six on UCI HAR. If asking the server lowers macro-F1 there, design D is not built.
- **UCI result: passed.** Asking about the 21% of windows the phone was unsure of raised macro-F1 from 0.808 to 0.835 (+0.027 [0.011, 0.041], better
  for 25 of 30 people). On those windows the server was right 66% of the time, the phone 54%.
- **Only for unsure windows.** Answering everything with the six gave 0.749 on UCI, worse than the phone alone. Models that rely on the phone's angle
  do badly there (the CNN alone: 0.18).
- **Size:** the five extra model files are 0.8 MB together. The phone could hold them, so building a server for this still has to be justified.
- **Server or phone? Rule, fixed before building either.** The second opinion can come from the gateway or from the same five models running in the
  browser. Choose the phone if its answers match the server's (same label on at least 99.9% of windows), the extra download is at most 5 MB
  compressed, and one window takes at most 100 ms on a phone. That time can only be estimated on this laptop, so near the limit the answer stays
  provisional. Otherwise choose the server, if macro-F1 still rises, with an interval above zero, when recordings are replayed through the
  real page and gateway. If neither holds, design C stays the recommendation.
- **Built:** `?ask` on the phone page and `/second_opinion` on the gateway. The phone shows its own answer at once and corrects it when the reply comes.
  After 1 s, or when the next answer comes, its own answer stands. No window is sent twice, no device id is sent and nothing is stored.
- **Result: run them on the phone.** The browser's version matches the gateway's on 99.92% of windows, is a 4.2 MB download, and should take 7–90 ms
  a window on a phone. All three parts pass; the time is an estimate, so this stays provisional. It is not on the public page.
- **The server version works too:** macro-F1 0.818 to 0.851 (+0.033 [0.017, 0.049]) in a live replay, and the phone's own answers when the server is gone.
  But it sends 1.5 MB an hour, 70% of what streaming everything in the same format would take, for the same gain.
- **More evidence:** [full results](results/second_opinion.md), [the four designs compared](design.md)
- **Evidence:** [comparison](results/phone_and_server.json), [UCI](results/phone_and_server_uci.json); code in `training/phone_and_server.py`, `server_models.py`, `server_on_uci.py`

## Mistakes worth remembering
- **The replay stream repeated itself (2026-12-26).** An old `train_stream.npy` on the development machine joined UCI
  windows without removing their 50% overlap, so every 1.28 s overlap was sent twice. `scripts/prepare_data.py` was already right, and the file was
  rebuilt with it. Timing and drop rates depend on timestamps rather than signal content, so the load tests are not expected to change;
  they were not rerun.
- **ONNX Runtime ignored the CPU limit (2026-12-26).** Its threads did not respect pinning, which can distort per-core measurements. It is now
  set to one thread in the service.
- **The broker confirmed data it had not saved (2026-12-26).** Redpanda's Docker image turns `write_caching_default` on, so
  "stored" can mean "in memory". The first test that killed the broker lost confirmed samples. It is now off, and the
  services refuse to start if the topic has it on.
- **The gateway looked healthy while refusing everything (2026-12-26).** After that loss its producer failed permanently, but
  `/healthz` still said ok. The producer no longer has that failure, and the health check now asks the broker and the database.
- **"Forget idle phones" used the wrong clock (2026-12-26).** It compared with the time now, so a worker catching up on old data
  would have forgotten phones that were still sending. It now uses the times in the log.
- **Three tools reported usage by default (2026-12-26).** ONNX Runtime, Redpanda and Grafana send statistics to their makers unless
  told not to. All three are switched off here.
- **The laptop's clock jumps (2026-12-26).** Its Linux clock runs 3.4% slow (24.3 s against 25.1 s on Windows), so the system moves
  it forward about 1.1 s every 32 s. The first crash and cost measurements used that clock, so their pauses and delays could be up
  to a second out. They were thrown away and repeated on a clock that never jumps (`pipeline/clock.py`). What was lost or wrong
  was not affected. The other timings in this project already used the steady clock, and are about 3.4% too short.

- **The published phone page could not load its model (2026-12-26).** It worked locally, but Hugging Face serves binary files from
  another address, which the page's own security policy blocked. Found by opening the live page straight after publishing; the policy
  now allows `hf.co`.

## Adding an entry
Add it in the same commit as the change: the problem, the options tried, the decision, what it cost, its limits, and a link
to the evidence. Mark it Open, Provisional or Decided.
