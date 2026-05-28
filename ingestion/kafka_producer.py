"""
Kafka-style producer: reads orders from CSV and "publishes" them as a stream.

Real Kafka equivalent:
    from kafka import KafkaProducer
    producer = KafkaProducer(bootstrap_servers='localhost:9092')
    producer.send('orders', value=json.dumps(record).encode())

Here we write to a JSONL file (one JSON object per line) as the message queue.
The pattern is identical — swap the file write for a real Kafka send and
this becomes production code.
"""

import csv
import json
import time
import random
from pathlib import Path
from datetime import datetime

RAW_DIR   = Path(__file__).parent.parent / "data" / "raw"
QUEUE_DIR = Path(__file__).parent.parent / "data" / "queue"
QUEUE_DIR.mkdir(exist_ok=True)

TOPIC_FILE = QUEUE_DIR / "orders_topic.jsonl"   # our "Kafka topic"


def produce(batch_size: int = 1000, delay_ms: int = 0) -> None:
    """
    Read orders from CSV and publish to the message queue.

    Args:
        batch_size: How many records to stream per run (simulate incremental load)
        delay_ms:   Simulated network latency per message (0 = instant for tests)
    """
    orders_csv = RAW_DIR / "orders.csv"
    if not orders_csv.exists():
        raise FileNotFoundError("Run data/generate_data.py first.")

    published = 0
    with open(orders_csv, newline="") as infile, open(TOPIC_FILE, "a") as outfile:
        reader = csv.DictReader(infile)
        for i, row in enumerate(reader):
            if i >= batch_size:
                break

            # Enrich with metadata (Kafka message schema)
            message = {
                "topic":     "orders",
                "partition": i % 3,             # simulate 3 partitions
                "offset":    i,
                "timestamp": datetime.utcnow().isoformat(),
                "key":       row["customer_id"],
                "value":     row,
            }
            outfile.write(json.dumps(message) + "\n")
            published += 1

            if delay_ms > 0:
                time.sleep(delay_ms / 1000)

    print(f"[Producer] Published {published} messages to topic 'orders'")
    print(f"  Queue file: {TOPIC_FILE}")


if __name__ == "__main__":
    produce(batch_size=5000)
