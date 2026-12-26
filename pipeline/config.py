import os

BROKERS = os.getenv("BROKERS", "localhost:9092")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://har:har@localhost:5432/har")
TOPIC = os.getenv("TOPIC", "samples")
PARTITIONS = int(os.getenv("PARTITIONS", "12"))          # the most workers that can share the work
STRIDE_S = float(os.getenv("STRIDE_S", "1.0"))
LATENESS_S = float(os.getenv("LATENESS_S", "60"))
SNAPSHOT_S = float(os.getenv("SNAPSHOT_S", "15"))        # a crash replays at most about this much
SESSION_TIMEOUT_MS = int(os.getenv("SESSION_TIMEOUT_MS", "6000"))   # how long until a dead worker is noticed
IDLE_S = float(os.getenv("IDLE_S", "600"))               # drop the samples of a device silent for this long
METRICS_PORT = int(os.getenv("METRICS_PORT", "9100"))
