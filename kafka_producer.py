"""Kafka producer: streams the CoverType dataset row-by-row into Kafka,
simulating a continuous ingestion pipeline feeding the SOM trainer
(mirrors McConnell's "interactive data mining" framing: data arrives
continuously and must be absorbed into a clustering model)."""
import json
import time
import numpy as np
from kafka import KafkaProducer

TOPIC = "taha-som-landcover-ingest"


def main(sample_limit=None):
    X = np.load("covtype_X.npy")
    y = np.load("covtype_y.npy")
    n = X.shape[0] if sample_limit is None else min(sample_limit, X.shape[0])

    producer = KafkaProducer(
        bootstrap_servers="localhost:9092",
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        linger_ms=5,
        batch_size=64 * 1024,
    )

    t0 = time.time()
    for i in range(n):
        msg = {"features": X[i].tolist(), "label": int(y[i]), "idx": i}
        producer.send(TOPIC, msg)
        if i % 50000 == 0:
            print(f"produced {i}/{n}")
    producer.flush()
    dt = time.time() - t0
    print(f"Done producing {n} records to '{TOPIC}' in {dt:.1f}s "
          f"({n/dt:.0f} msgs/sec)")


if __name__ == "__main__":
    import sys
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(limit)
