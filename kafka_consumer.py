"""Kafka consumer: drains the ingest topic and materializes a buffered
numpy array on disk, the hand-off point from streaming ingestion to the
batch SOM trainer."""
import json
import time
import numpy as np
from kafka import KafkaConsumer

TOPIC = "taha-som-landcover-ingest"


def main(expected=581012, out_prefix="buffered"):
    consumer = KafkaConsumer(
        TOPIC,
        bootstrap_servers="localhost:9092",
        auto_offset_reset="earliest",
        enable_auto_commit=False,
        consumer_timeout_ms=15000,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        fetch_max_wait_ms=500,
    )

    feats = []
    labels = []
    idxs = []
    t0 = time.time()
    for msg in consumer:
        rec = msg.value
        feats.append(rec["features"])
        labels.append(rec["label"])
        idxs.append(rec["idx"])
        if len(feats) % 50000 == 0:
            print(f"consumed {len(feats)}/{expected}")
        if len(feats) >= expected:
            break
    dt = time.time() - t0
    print(f"Consumed {len(feats)} records in {dt:.1f}s ({len(feats)/max(dt,1e-6):.0f} msgs/sec)")

    X = np.asarray(feats, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)
    order = np.argsort(idxs)
    X, y = X[order], y[order]
    np.save(f"{out_prefix}_X.npy", X)
    np.save(f"{out_prefix}_y.npy", y)
    print(f"Saved {out_prefix}_X.npy {X.shape}, {out_prefix}_y.npy {y.shape}")


if __name__ == "__main__":
    import sys
    expected = int(sys.argv[1]) if len(sys.argv) > 1 else 581012
    main(expected)
