"""
The front door: takes sensor data and answers questions. Holds no state, so any number can run.

A 200 means the broker has stored the data. Anything else means the phone should keep it and send it again;
sending twice is harmless.
"""
import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import numpy as np
import psycopg
from confluent_kafka import KafkaException, Producer
from fastapi import FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field

from pipeline import config, storage
from pipeline.kafka import create_topic
from pipeline.messages import WINDOW_BYTES, encode, unpack
from utils.predictor import ActivityModel
from utils.server_model import ServerModel
from utils.store import current, row

MAX_BATCH = 500
ACCEPTED = Counter("har_gateway_samples_total", "Samples stored by the broker")
REFUSED = Counter("har_gateway_refused_total", "Batches not stored; the phone must send them again", ["reason"])
CHANGES = Counter("har_gateway_activity_changes_total", "Activity changes stored, from phones that run the model themselves")
STORE_TIME = Histogram("har_gateway_store_seconds", "Time until the broker confirmed a batch",
                       buckets=(.002, .005, .01, .02, .05, .1, .2, .5, 1, 2, 5))
ASKED = Counter("har_gateway_second_opinions_total", "Windows a phone was unsure of and got a second opinion on")
ASK_REFUSED = Counter("har_gateway_second_opinions_refused_total", "Requests for a second opinion refused because too many were waiting")
ASK_TIME = Histogram("har_gateway_second_opinion_seconds", "Time to give a second opinion, waiting included",
                     buckets=(.002, .005, .01, .02, .05, .1, .2, .5, 1))
MAX_ASK_WINDOWS, MAX_ASKING = 3, 50
model, others = ActivityModel(), ServerModel()
asking = 0
one_at_a_time = ThreadPoolExecutor(1, "second-opinion")      # off the event loop, and never more than one core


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


class ActivityChange(BaseModel):
    at: float = Field(allow_inf_nan=False)           # the phone's clock, seconds since 1970
    activity: str
    confidence: float = Field(ge=0, le=1)


class ActivityChanges(BaseModel):
    user_id: int
    model_version: str = Field(max_length=64)
    changes: List[ActivityChange] = Field(min_length=1, max_length=MAX_BATCH)


@app.post("/activity_changes")
async def add_changes(body: ActivityChanges):
    """From a phone that runs the model itself (web/). There is nothing left to compute, so it skips the log and the
    workers. A 200 means Postgres has stored it."""
    if any(c.activity not in (*model.labels, "stopped") for c in body.changes):
        raise HTTPException(422, f"activity must be one of {[*model.labels, 'stopped']}")
    now, new = time.time(), 0
    try:
        async with app.state.db.connection(timeout=3) as c, c.cursor() as cur:
            for e in body.changes:
                await cur.execute(storage.ADD_CHANGE, (str(body.user_id), e.at, e.activity, e.confidence, body.model_version, now))
                new += cur.rowcount
    except psycopg.OperationalError:
        raise HTTPException(503, "not stored, send again")
    CHANGES.inc(new)
    return {"status": "stored", "new": new}


@app.post("/second_opinion")
async def second_opinion(request: Request):
    """Design D. Body: 1 to 3 windows the phone is unsure of, as 16-bit numbers (pipeline/messages.py). Returns the average of five
    models per window. Takes no device id and stores nothing. A phone does not wait long, so a full queue is refused, not joined."""
    global asking
    body = b""
    async for part in request.stream():
        body += part
        if len(body) > MAX_ASK_WINDOWS * WINDOW_BYTES:
            break
    if not body or len(body) % WINDOW_BYTES or len(body) > MAX_ASK_WINDOWS * WINDOW_BYTES:
        raise HTTPException(422, f"need 1..{MAX_ASK_WINDOWS} windows of {WINDOW_BYTES} bytes")
    if asking >= MAX_ASKING:
        ASK_REFUSED.inc()
        raise HTTPException(503, "busy")
    t0 = time.perf_counter()
    asking += 1
    try:
        probs = await asyncio.get_running_loop().run_in_executor(one_at_a_time, others.average, unpack(body))
    finally:
        asking -= 1
    ASK_TIME.observe(time.perf_counter() - t0)
    ASKED.inc(len(probs))
    return {"probs": np.round(probs, 4).tolist()}


@app.get("/devices/{user_id}/activity_changes")
async def get_changes(user_id: int, limit: int = Query(60, ge=1, le=3600)):
    async with app.state.db.connection() as c:
        rows = await (await c.execute(storage.CHANGES, (str(user_id), limit))).fetchall()
    return {"user_id": user_id, "changes": [{"at": a, "activity": b, "confidence": round(p, 4), "model_version": v} for a, b, p, v in rows[::-1]]}


@app.get("/healthz")
async def healthz():
    """Healthy means it can do both jobs: store data and answer questions."""
    try:
        await asyncio.to_thread(app.state.log.p.list_topics, config.TOPIC, 2)
    except KafkaException:
        raise HTTPException(503, "the broker is not reachable")
    try:
        async with app.state.db.connection(timeout=2) as c:
            await c.execute("SELECT 1")
    except psycopg.OperationalError:
        raise HTTPException(503, "the database is not reachable")
    return {"status": "ok"}


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


app.mount("/phone", StaticFiles(directory=Path(__file__).resolve().parent.parent / "web", html=True))
