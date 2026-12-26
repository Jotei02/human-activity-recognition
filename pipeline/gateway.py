"""
The front door: takes sensor data and answers questions. Holds no state, so any number can run.

A 200 means the broker has stored the data. Anything else means the phone should keep it and send it again;
sending twice is harmless.
"""
import asyncio
import threading
import time
from contextlib import asynccontextmanager
from typing import List

import numpy as np
from confluent_kafka import KafkaException, Producer
from fastapi import FastAPI, HTTPException, Query, Response, WebSocket, WebSocketDisconnect
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel

from pipeline import config, storage
from pipeline.kafka import create_topic
from pipeline.messages import encode
from utils.predictor import ActivityModel
from utils.store import current, row

MAX_BATCH = 500
ACCEPTED = Counter("har_gateway_samples_total", "Samples stored by the broker")
REFUSED = Counter("har_gateway_refused_total", "Batches not stored; the phone must send them again", ["reason"])
STORE_TIME = Histogram("har_gateway_store_seconds", "Time until the broker confirmed a batch",
                       buckets=(.002, .005, .01, .02, .05, .1, .2, .5, 1, 2, 5))
model = ActivityModel()


class Log:
    """The producer, with confirmations handed back to asyncio."""
    def __init__(self):
        # Not idempotent on purpose. Repeated or reordered batches are harmless here (windows go by sensor time),
        # while an idempotent producer stops for good if the broker ever loses its place.
        self.p = Producer({"bootstrap.servers": config.BROKERS, "acks": "all", "enable.idempotence": False, "linger.ms": 5,
                           "delivery.timeout.ms": 5000, "request.timeout.ms": 3000, "queue.buffering.max.messages": 20000,
                           "partitioner": "murmur2_random"})
        self.open = True
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()

    def _poll(self):
        while self.open:
            self.p.poll(0.05)

    async def append(self, key: str, value: bytes):
        loop = asyncio.get_running_loop()
        done = loop.create_future()

        def finish(err):
            if not done.done():
                done.set_result(err)
        self.p.produce(config.TOPIC, value, key, on_delivery=lambda err, _: loop.call_soon_threadsafe(finish, err))
        return await done

    def close(self):
        self.p.flush(5)
        self.open = False
        self.thread.join(1)


@asynccontextmanager
async def lifespan(app):
    await asyncio.to_thread(create_topic)
    await asyncio.to_thread(storage.create_schema, config.DATABASE_URL)
    app.state.log = Log()
    async with AsyncConnectionPool(config.DATABASE_URL, min_size=1, max_size=8, open=False) as pool:
        app.state.db = pool
        yield
        await asyncio.to_thread(app.state.log.close)


app = FastAPI(title="HAR gateway", lifespan=lifespan)


class SensorBatch(BaseModel):
    """samples[i] = [ax, ay, az, gx, gy, gz] at ts[i], in g and rad/s."""
    user_id: int
    ts: List[float]
    samples: List[List[float]]


@app.post("/ingest_batch")
async def ingest_batch(batch: SensorBatch):
    n = len(batch.ts)
    if not 1 <= n <= MAX_BATCH or len(batch.samples) != n or any(len(s) != 6 for s in batch.samples):
        raise HTTPException(422, f"need 1..{MAX_BATCH} timestamps and as many rows of 6 values")
    if not np.isfinite(batch.ts).all() or not np.isfinite(batch.samples).all():
        raise HTTPException(422, "values must be finite numbers")
    t0 = time.perf_counter()
    try:
        err = await app.state.log.append(str(batch.user_id), encode(time.time(), batch.ts, batch.samples))
    except BufferError:                              # the broker is not keeping up: push back, don't pile up
        REFUSED.labels("queue_full").inc()
        raise HTTPException(503, "busy, send again later")
    except KafkaException as e:
        REFUSED.labels("client").inc()
        raise HTTPException(503, f"not stored, send again ({e.args[0].name()})")
    if err is not None:
        REFUSED.labels("broker").inc()
        raise HTTPException(503, "not stored, send again")
    STORE_TIME.observe(time.perf_counter() - t0)
    ACCEPTED.inc(n)
    return {"status": "stored", "samples": n}


async def recent(device, limit):
    async with app.state.db.connection() as c:
        rows = await (await c.execute(storage.RECENT, (str(device), limit))).fetchall()
    if not rows:
        return None, None
    return [(e, end, np.array(p), at) for e, end, p, at, _ in rows[::-1]], rows[0][4]


@app.get("/devices/{user_id}/latest")
async def latest(user_id: int):
    rows, version = await recent(user_id, 20)
    if rows is None:
        raise HTTPException(404, "no prediction for this device yet")
    return {"user_id": user_id, "model_version": version, **current(rows, model.labels, uncertain_below=model.uncertain_below)}


@app.get("/devices/{user_id}/history")
async def history(user_id: int, limit: int = Query(60, ge=1, le=3600)):
    rows, version = await recent(user_id, limit)
    if rows is None:
        raise HTTPException(404, "no prediction for this device yet")
    return {"user_id": user_id, "model_version": version, "predictions": [row(r, model.labels) for r in rows]}


@app.websocket("/devices/{user_id}/live")
async def live(ws: WebSocket, user_id: int):
    """Sends the current activity each time a newer window is predicted."""
    await ws.accept()
    gone = asyncio.create_task(ws.receive())         # a viewer who leaves is noticed even if nothing is being sent
    last = None
    try:
        while not gone.done():
            rows, version = await recent(user_id, 20)
            if rows and rows[-1][:2] != last:
                last = rows[-1][:2]
                await ws.send_json({"user_id": user_id, "model_version": version,
                                    **current(rows, model.labels, uncertain_below=model.uncertain_below)})
            await asyncio.wait([gone], timeout=0.25)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        gone.cancel()


@app.get("/healthz")
async def healthz():
    """Healthy means it can do both jobs: store data and answer questions."""
    try:
        await asyncio.to_thread(app.state.log.p.list_topics, config.TOPIC, 2)
    except KafkaException:
        raise HTTPException(503, "the broker is not reachable")
    async with app.state.db.connection(timeout=2) as c:
        await c.execute("SELECT 1")
    return {"status": "ok"}


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
