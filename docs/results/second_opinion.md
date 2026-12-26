# A second opinion when the phone is unsure: from a server, or on the phone? (2026-12-26)

Design D. The phone answers alone; when its 3-second average is unsure, five more models look at the same windows and all six are
averaged. Those five can run in the gateway (**D-server**) or in the browser (**D-phone**). The rule for choosing was fixed first:
[decision log](../decisions.md#15-ask-for-a-second-opinion-when-the-phone-is-unsure-design-d).

**Data:** UCI HAR, all 30 people, "laying" left out: 3.2 hours, 9,789 answers. No model here was trained on it.

## 1. D-server, end to end
240 phones at once, in real time, running the page's own JavaScript against the real gateway. Macro-F1 is per person, then
averaged, with 95% intervals over people.

| | Phone alone | With second opinion | Gain | Got one when unsure |
| --- | --- | --- | --- | --- |
| Normal (3 runs, identical scores) | 0.818 | **0.851** | +0.033 [0.017, 0.049] | 100% |
| 100 ms or 300 ms added to each request | 0.818 | 0.851 | +0.033 [0.017, 0.049] | 100% |
| Gateway killed mid-run | 0.818 | 0.849 | +0.031 [0.015, 0.046] | 96% |
| No server at all | 0.818 | 0.818 | 0 | 0% |

- **24 people got better scores, 6 got worse.** The phone was unsure of 25% of its answers. On those it was right 59% of the time
  alone and 71% with help.
- **Without the server, nothing breaks.** Every answer was then the phone's own. After the kill, help was missing for 3.3 s.
- **Time to the better answer:** half within 3.3–3.4 ms, 99% within 10–45 ms over three runs, plus the network's round trip.
- **Processor:** 0.48–0.52 core per 1,000 phones, scaled up from 240.
- **It sends a lot.** 33% of windows are sent, 1.5 MB an hour. Streaming *all* sensor data in the same number format would be 2.2 MB. Windows
  overlap by more than half, so neighbouring ones repeat most of their data. Each window is sent at most once.

## 2. D-phone: the same five models in the browser
ONNX Runtime Web 1.31.1, WebAssembly, one thread, run in Node.js on the laptop.

| Rule | Limit | Measured | |
| --- | --- | --- | --- |
| Same label as the gateway | at least 99.9% of windows | 99.92% (9,781 of 9,789) | Pass, barely |
| Extra download, compressed | at most 5 MB | 4.2 MB, of which 3.8 MB is the runtime | Pass |
| Time per window on a phone | at most 100 ms | **estimated** 7–90 ms | Pass, provisional |

- **The time is an estimate.** On the laptop the five take 1.27 ms (median), 3.3 times the phone's current model. That model took
  2–27 ms on a real phone, so the five should take about 7–90 ms. No phone has run them.
- **Macro-F1 is the same as D-server's:** 0.851, a gain of +0.033 [0.017, 0.049].
- **Not included:** loading the models once (0.3 s on the laptop) and the first window, which is slower (29 ms on the laptop).

## How far to trust this
- **One way of wearing the phone.** With phones turned to random angles, an earlier test found a gain of only +0.009 [-0.003, 0.021].
- **"Sure" is not more reliable.** Sure answers were right 92% of the time with and without help; there are slightly more of them (77%, was 75%).
- **The network was simulated** by adding a fixed delay. Real mobile networks also lose connections and vary.
- **Sender and server shared the same two cores.**

Machine: Intel Core i5-13420H, WSL2. Data: [second_opinion.jsonl](second_opinion.jsonl), [models_in_browser.json](models_in_browser.json).
Repeat with `docker compose up --build --wait`, then `python -m pipeline.ask_test` (`--delay 300`, `--kill-at 25`, `--down`) and
`python scripts/models_in_browser.py --help`.
