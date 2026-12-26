"""
Reads the log, keeps each device's window, predicts, and writes to Postgres.

What makes a crash harmless:
  * A snapshot holds a partition's windows AND the position in the log they correspond to.
  * On taking over a partition, a worker loads its snapshot and reads the log again from that position.
  * Windows are a pure function of the messages, so the replay makes the same ones, and the primary key drops them.
  * If anything fails, the worker exits and is started again. There is no half-recovered state to reason about.

    python -m pipeline.worker
"""
import hashlib
import logging
import signal
import time

import numpy as np
import psycopg
from confluent_kafka import Consumer, TopicPartition
from prometheus_client import Counter, Gauge, Histogram, start_http_server

from pipeline import config, storage
from pipeline.kafka import create_topic
from pipeline.messages import decode
from pipeline.state import PartitionState
from utils.predictor import ActivityModel

log = logging.getLogger("worker")
MESSAGES = Counter("har_worker_messages_total", "Deliveries read from the log")
BAD = Counter("har_worker_bad_messages_total", "Messages that could not be read, skipped")
WINDOWS = Counter("har_worker_predictions_total", "Predictions by activity", ["activity"])
REPEATS = Counter("har_worker_repeated_predictions_total", "Predictions already stored (after a replay)")
UNSURE = Counter("har_worker_uncertain_total", "Single windows below the confidence threshold. A rise can mean the input has changed")
DELAY = Histogram("har_worker_delay_seconds", "From the gateway receiving the data to the prediction being stored",
                  buckets=(.01, .02, .05, .1, .2, .5, 1, 2, 5, 10, 30, 60))
SNAPSHOT_TIME = Histogram("har_worker_snapshot_seconds", "Time to write one partition's snapshot")
OWNED = Gauge("har_worker_partitions", "Partitions this worker owns")
DEVICES = Gauge("har_worker_devices", "Devices with a window in memory")
LAG = Gauge("har_worker_lag_messages", "Messages in the log not processed yet", ["partition"])


class Worker:
    def __init__(self):
        self.model = ActivityModel()
        self.version = hashlib.sha256(self.model.path.read_bytes()).hexdigest()[:12]
        self.model.probabilities(np.zeros((1, 128, 6), np.float32))      # the first call is slow
        self.db = psycopg.connect(config.DATABASE_URL)
        self.parts: dict = {}                                            # partition -> PartitionState
        self.due: dict = {}                                              # partition -> when to save it next
        self.running = True
        self.consumer = Consumer({
            "bootstrap.servers": config.BROKERS, "group.id": "har-workers", "enable.auto.commit": False,
            "auto.offset.reset": "earliest", "partition.assignment.strategy": "cooperative-sticky",
            "session.timeout.ms": config.SESSION_TIMEOUT_MS, "heartbeat.interval.ms": config.SESSION_TIMEOUT_MS // 3})

    # Partitions arriving and leaving -----------------------------------------------------------------------

    def on_assign(self, consumer, tps):
        t0 = time.perf_counter()
        for tp in tps:
            with self.db.transaction(), self.db.cursor() as cur:
                saved = storage.read_snapshot(cur, config.TOPIC, tp.partition)
            s = (PartitionState.load(saved, config.STRIDE_S, config.LATENESS_S) if saved
                 else PartitionState(config.STRIDE_S, config.LATENESS_S))
            low, high = consumer.get_watermark_offsets(TopicPartition(config.TOPIC, tp.partition), timeout=10)
            if not low <= s.next_offset <= high:
                if saved:                    # the log was deleted, or expired while no worker was running
                    log.error("partition %d: position %d is not in the log (%d..%d); continuing from %d",
                              tp.partition, s.next_offset, low, high, low)
                    s.forget_idle(-1)
                s.next_offset = low
            tp.offset = s.next_offset
            self.parts[tp.partition] = s
            # Spread the saves out, so they do not all pause the worker at once.
            self.due[tp.partition] = time.monotonic() + config.SNAPSHOT_S * (0.5 + tp.partition / config.PARTITIONS / 2)
            log.info("partition %d: %d devices, reading from %d of %d", tp.partition, len(s.devices), s.next_offset, high)
        consumer.incremental_assign(tps)
        OWNED.set(len(self.parts))
        log.info("took over %d partitions in %.2f s", len(tps), time.perf_counter() - t0)

    def on_revoke(self, consumer, tps):
        """An orderly hand-over: save first, so the next worker has nothing to replay."""
        with self.db.transaction(), self.db.cursor() as cur:
            for tp in tps:
                if tp.partition in self.parts:
                    self.save(cur, tp.partition)
        self.on_lost(consumer, tps)

    def on_lost(self, consumer, tps):
        for tp in tps:
            self.parts.pop(tp.partition, None)
            self.due.pop(tp.partition, None)
        consumer.incremental_unassign(tps)
        OWNED.set(len(self.parts))

    def save(self, cur, partition):
        t0, s = time.perf_counter(), self.parts[partition]
        s.forget_idle(config.IDLE_S)
        storage.write_snapshot(cur, config.TOPIC, partition, s.next_offset, s.dump())
        self.due[partition] = time.monotonic() + config.SNAPSHOT_S
        SNAPSHOT_TIME.observe(time.perf_counter() - t0)

    # The loop ----------------------------------------------------------------------------------------------

    def step(self):
        messages, windows = self.consumer.consume(num_messages=200, timeout=0.05), []
        for m in messages:
            if m.error():
                raise RuntimeError(m.error())
            s = self.parts.get(m.partition())
            if s is None or m.offset() < s.next_offset:
                continue                      # handed over while this batch was on its way
            try:
                received_at, ts, x = decode(m.value())
                device = m.key().decode()
                windows += [(device, received_at, w) for w in s.add(device, received_at, ts, x)]
            except (ValueError, AttributeError) as e:      # one bad message must not stop everyone
                BAD.inc()
                log.warning("skipped message %d/%d: %s", m.partition(), m.offset(), e)
            s.next_offset = m.offset() + 1
        MESSAGES.inc(len(messages))
        due = [p for p, at in self.due.items() if at <= time.monotonic()]
        if not windows and not due:
            return
        probs = self.model.probabilities(np.stack([w.data for _, _, w in windows])) if windows else []
        now = time.time()
        with self.db.transaction(), self.db.cursor() as cur:      # predictions and positions, or neither
            new = storage.write_predictions(cur, [(d, w.epoch, w.end, p.tolist(), self.version, at, now)
                                                  for (d, at, w), p in zip(windows, probs)])
            for p in due:
                self.save(cur, p)
        stored = time.time()
        REPEATS.inc(len(windows) - new)
        for (_, at, _), p in zip(windows, probs):
            DELAY.observe(max(0.0, stored - at))
            WINDOWS.labels(self.model.labels[int(p.argmax())]).inc()
            UNSURE.inc(float(p.max()) < self.model.uncertain_below)
        if due:
            DEVICES.set(sum(len(s.devices) for s in self.parts.values()))
            for p, s in self.parts.items():
                _, high = self.consumer.get_watermark_offsets(TopicPartition(config.TOPIC, p), cached=True)
                LAG.labels(p).set(max(0, high - s.next_offset))

    def run(self):
        self.consumer.subscribe([config.TOPIC], on_assign=self.on_assign, on_revoke=self.on_revoke, on_lost=self.on_lost)
        try:
            while self.running:
                self.step()
            log.info("stopping: handing over")
        finally:
            if not self.running:
                self.consumer.close()          # calls on_revoke, which saves


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    create_topic()
    storage.create_schema(config.DATABASE_URL)
    start_http_server(config.METRICS_PORT)
    w = Worker()

    def stop(*_):
        w.running = False
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    w.run()


if __name__ == "__main__":
    main()
