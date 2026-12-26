# What a crash costs, and what avoiding it costs (2026-12-26)

Two designs run the same model on the same data. The **single server** keeps everything in memory. The **pipeline** is a
gateway, a log (Redpanda), workers and a database (Postgres). Why it is built this way: [decision log](../decisions.md), entry 12.

## 1. Kill a part mid-run
60 simulated phones send recorded motion for 40 s, one batch per second each, and send a batch again if it is not accepted.
One part is killed without warning and started again. Then all 2,280 expected predictions are compared with a run of the same data
without a crash. Three runs per row, killed after 15, 20 and 25 s; the table gives the lowest and highest.

| What is killed | Predictions lost | Wrong or repeated | Typical phone waits | Worst phone waits |
| --- | --- | --- | --- | --- |
| Pipeline: one of two workers | **0** | 0 | 1.0 s (no pause) | 6.2–6.4 s |
| Pipeline: the only worker | **0** | 0 | 4.9–5.9 s | 5.5–6.4 s |
| Pipeline: gateway | **0** | 0 | 2.0–2.5 s | 2.5–3.1 s |
| Pipeline: broker | **0** | 0 | 2.2–2.4 s | 2.9–3.0 s |
| Pipeline: database | **0** | 0 | 6.1–6.7 s | 6.6–7.2 s |
| Single server | **840–1,440** | 0 | 2.5 s | 3.0 s |

*Waits* is the longest time between two new predictions around the crash. Without a crash it is 1 s.

- **The single server loses two things.** 180 predictions (three per phone) are never made, because the half-filled windows are gone.
  The other 660–1,260 had been made, but their history was only in memory. That part grows the longer the server has been running.
- **The single server comes back faster than a worker.** It has nothing to reload. The pipeline is about not losing data, not
  about shorter pauses.
- **With two workers, only the killed worker's phones wait.** The broker takes up to 6 s to decide a worker is dead
  (`SESSION_TIMEOUT_MS`). A lower value shortens the wait, but a slow worker may then be declared dead by mistake.
- **While the database is down, the gateway keeps accepting data.** Predictions are late, not lost.

## 2. What the extra parts cost
200 phones for 20 s, three runs each, lowest and highest:

| | Single server | Pipeline |
| --- | --- | --- |
| Processor use, in cores | 0.31–0.34 | 0.51–0.53 |
| Data sent → prediction stored, median | 2.6–2.7 ms | 37.7–38.1 ms |
| Data sent → prediction stored, 99% within | 4.0–6.1 ms | 65–66 ms |
| Parts to run | 1 | 4, plus dashboards |

Of the pipeline's use, the gateway takes 0.22–0.24 core, the workers 0.12–0.13, the broker 0.11 and the database 0.05–0.08.
The dashboards are not counted. The added 60 ms is small beside the second a phone spends collecting each batch.

## How far to trust this
- **Not quite the same conditions.** The pipeline ran in Docker containers and the single server as an ordinary process, so part of the
  difference in cost may come from Docker. The senders and every pipeline container were limited to the same two cores.
- **Processes were killed; the power was not cut.** One broker and one database share one disk. Losing it loses the data.
- **One load level.** 200 phones is far from the limit of either design. How the pipeline scales with more workers is not measured.
- **The laptop's clock jumps** forward by about 1.1 s every 32 s, because its Linux clock runs 3.4% slow. These runs use a clock that
  never jumps, so times are about 3.4% too short rather than up to a second wrong. Earlier runs on the jumping clock were thrown away.

Machine: Intel Core i5-13420H, WSL2.

Data: [kill_test.jsonl](kill_test.jsonl), [pipeline_capacity.jsonl](pipeline_capacity.jsonl). Repeat one row, using your own prepared data
(or `--synthetic`), with:

```bash
export COMPOSE_FILE=compose.yaml:pipeline/two-cores.yaml
docker compose up --build --wait
python -m pipeline.kill_test --design b --compose --workers 2 --victim worker --kill-at 20 --settle 10
python -m pipeline.kill_test --design a --kill-at 20 --settle 10
python -m pipeline.capacity --users 200
```
