"""Postgres: predictions, and each partition's latest snapshot."""
import psycopg

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    device text NOT NULL, epoch int NOT NULL, window_end double precision NOT NULL,
    probs real[] NOT NULL, model text NOT NULL,
    received_at double precision NOT NULL, predicted_at double precision NOT NULL,
    PRIMARY KEY (device, epoch, window_end)      -- a replay after a crash cannot write a window twice
);
CREATE TABLE IF NOT EXISTS activity_changes (       -- from phones that run the model themselves
    device text NOT NULL, at double precision NOT NULL, activity text NOT NULL, confidence real NOT NULL,
    model text NOT NULL, received_at double precision NOT NULL,
    PRIMARY KEY (device, at)                     -- sent again after a lost reply: stored once
);
CREATE TABLE IF NOT EXISTS snapshots (
    topic text NOT NULL, part int NOT NULL, next_offset bigint NOT NULL,
    state bytea NOT NULL, taken_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (topic, part)
);
ALTER TABLE snapshots ALTER COLUMN state SET STORAGE EXTERNAL;   -- raw sensor data: compressing it is slow
"""
LOCK = 72170                                     # several services may start at the same moment


def create_schema(url):
    with psycopg.connect(url) as c:
        c.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK,))
        c.execute(SCHEMA)


def write_predictions(cur, rows):
    """rows: (device, epoch, window end, probabilities, model, received at, predicted at). Returns how many were new."""
    if not rows:
        return 0
    cur.executemany("INSERT INTO predictions VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING", rows)
    return cur.rowcount


def write_snapshot(cur, topic, part, next_offset, state: bytes):
    # A worker that was only slow, not dead, must not put an older snapshot over a newer one.
    cur.execute("""INSERT INTO snapshots VALUES (%s, %s, %s, %s) ON CONFLICT (topic, part) DO UPDATE
                   SET next_offset = excluded.next_offset, state = excluded.state, taken_at = now()
                   WHERE snapshots.next_offset <= excluded.next_offset""", (topic, part, next_offset, state), binary=True)


def read_snapshot(cur, topic, part):
    r = cur.execute("SELECT state FROM snapshots WHERE topic = %s AND part = %s", (topic, part), binary=True).fetchone()
    return None if r is None else bytes(r[0])


RECENT = """SELECT epoch, window_end, probs, predicted_at, model FROM predictions
            WHERE device = %s ORDER BY epoch DESC, window_end DESC LIMIT %s"""

ADD_CHANGE = "INSERT INTO activity_changes VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING"
CHANGES = "SELECT at, activity, confidence, model FROM activity_changes WHERE device = %s ORDER BY at DESC LIMIT %s"
