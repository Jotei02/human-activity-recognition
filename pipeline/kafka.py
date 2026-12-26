import time

from confluent_kafka import KafkaException
from confluent_kafka.admin import AdminClient, ConfigResource, NewTopic, ResourceType

from pipeline import config


def check_durable(admin):
    """A 200 from the gateway promises the data is on disk. Redpanda's write caching breaks that promise
    silently: a broker crash lost confirmed messages (docs/decisions.md, entry 12)."""
    topic = ConfigResource(ResourceType.TOPIC, config.TOPIC)
    setting = admin.describe_configs([topic])[topic].result(10).get("write.caching")      # Kafka has no such setting
    if setting is not None and setting.value == "true":
        raise RuntimeError(f"topic {config.TOPIC} has write.caching on; set write_caching_default=false on the broker")


def create_topic(wait_s=60):
    """Wait for the broker, then create the topic if it does not exist."""
    admin, end = AdminClient({"bootstrap.servers": config.BROKERS}), time.time() + wait_s
    while True:
        try:
            if config.TOPIC in admin.list_topics(timeout=5).topics:
                return check_durable(admin)
            for f in admin.create_topics([NewTopic(config.TOPIC, config.PARTITIONS, 1)]).values():
                f.result()
        except KafkaException as e:
            if "TOPIC_ALREADY_EXISTS" not in str(e) and time.time() > end:
                raise
            time.sleep(1)
