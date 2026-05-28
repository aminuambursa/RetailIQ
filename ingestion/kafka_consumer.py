"""
Kafka-style consumer: reads messages from the queue and writes to SQLite.

Real Kafka equivalent:
    from kafka import KafkaConsumer
    consumer = KafkaConsumer('orders', bootstrap_servers='localhost:9092')
    for message in consumer:
        process(json.loads(message.value))

This consumer:
1. Reads JSONL messages from the simulated topic file
2. Validates each message
3. Writes to SQLite in micro-batches (efficient, avoids per-row transactions)
4. Tracks offset so it can resume without reprocessing (Kafka's "consumer group" concept)
"""

import json
import sqlite3
from pathlib import Path

QUEUE_DIR    = Path(__file__).parent.parent / "data" / "queue"
DB_PATH      = Path(__file__).parent.parent / "data" / "retailiq.db"
TOPIC_FILE   = QUEUE_DIR / "orders_topic.jsonl"
OFFSET_FILE  = QUEUE_DIR / ".consumer_offset"   # tracks last processed message


def _get_last_offset() -> int:
    """Read committed offset (last successfully processed message index)."""
    if OFFSET_FILE.exists():
        return int(OFFSET_FILE.read_text().strip())
    return 0


def _commit_offset(offset: int) -> None:
    OFFSET_FILE.write_text(str(offset))


def _validate_message(msg: dict) -> bool:
    required = {"order_id", "customer_id", "product_id", "order_date", "total_amount"}
    value = msg.get("value", {})
    return all(k in value for k in required)


def consume(max_messages: int = 5000) -> int:
    """
    Poll the topic and process unread messages.
    Returns the number of new messages processed.
    """
    if not TOPIC_FILE.exists():
        print("[Consumer] No topic file found. Run the producer first.")
        return 0

    start_offset = _get_last_offset()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    processed = 0
    batch = []
    BATCH_SIZE = 500

    with open(TOPIC_FILE) as f:
        for i, line in enumerate(f):
            if i < start_offset:
                continue
            if processed >= max_messages:
                break

            line = line.strip()
            if not line:
                continue

            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue

            if not _validate_message(msg):
                continue

            row = msg["value"]
            batch.append((
                row["order_id"],
                row["customer_id"],
                row["product_id"],
                row["order_date"],       # date_key in our schema
                int(row["quantity"]),
                float(row["unit_price"]),
                float(row["discount"]),
                float(row["total_amount"]),
                row["status"],
                row["payment_method"],
                row["channel"],
            ))

            if len(batch) >= BATCH_SIZE:
                _flush_batch(cursor, batch)
                batch.clear()

            processed += 1
            _commit_offset(start_offset + processed)

    if batch:
        _flush_batch(cursor, batch)

    conn.commit()
    conn.close()
    print(f"[Consumer] Processed {processed} new messages from offset {start_offset}")
    return processed


def _flush_batch(cursor: sqlite3.Cursor, batch: list) -> None:
    """Write a batch of rows to fact_orders with INSERT OR IGNORE (idempotent)."""
    cursor.executemany(
        """INSERT OR IGNORE INTO fact_orders
           (order_id, customer_id, product_id, date_key,
            quantity, unit_price, discount, total_amount,
            status, payment_method, channel)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        batch,
    )


if __name__ == "__main__":
    n = consume(max_messages=60000)
    print(f"Total messages consumed: {n}")
