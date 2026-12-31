"""Benchmark: naive single-process batch SOM vs data-parallel batch SOM
(multiprocessing across shards) on the UCI CoverType dataset (581,012
rows x 54 features). Writes the measured wall-clock time, speedup and
quantization error for each worker count into ClickHouse.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import time
import socket
import numpy as np
from clickhouse_driver import Client
from som import train_batch_som, quantization_error

CH_DB = "parallel_som_landcover"
CH_TABLE = "som_benchmark_runs"

GRID_W, GRID_H = 10, 10
EPOCHS = 5
WORKER_COUNTS = [1, 2, 4, 8, 16]


def ensure_table(client):
    client.execute(f"""
        CREATE TABLE IF NOT EXISTS {CH_DB}.{CH_TABLE} (
            run_ts          DateTime DEFAULT now(),
            n_workers       UInt16,
            n_samples       UInt32,
            n_features      UInt16,
            grid_w          UInt16,
            grid_h          UInt16,
            epochs          UInt16,
            wall_seconds    Float64,
            speedup_vs_naive Float64,
            quantization_error Float64,
            host            String
        ) ENGINE = MergeTree() ORDER BY run_ts
    """)


def main(n_samples=None):
    X = np.load("covtype_X.npy")
    if n_samples:
        X = X[:n_samples]
    print(f"Dataset: {X.shape[0]} samples x {X.shape[1]} features")

    client = Client(host="localhost", port=9000)
    client.execute(f"CREATE DATABASE IF NOT EXISTS {CH_DB}")
    ensure_table(client)

    results = []
    naive_time = None
    for w in WORKER_COUNTS:
        t0 = time.time()
        codebook, history = train_batch_som(
            X, grid_w=GRID_W, grid_h=GRID_H, epochs=EPOCHS, n_workers=w, seed=42
        )
        dt = time.time() - t0
        qe = history[-1]["quantization_error"]
        if w == 1:
            naive_time = dt
        speedup = naive_time / dt if naive_time else 1.0
        print(f"workers={w:>2}  time={dt:7.2f}s  speedup={speedup:5.2f}x  "
              f"final_qe={qe:.4f}")
        results.append({
            "n_workers": w, "wall_seconds": dt, "speedup": speedup,
            "quantization_error": qe,
        })
        client.execute(
            f"INSERT INTO {CH_DB}.{CH_TABLE} "
            "(n_workers, n_samples, n_features, grid_w, grid_h, epochs, "
            "wall_seconds, speedup_vs_naive, quantization_error, host) VALUES",
            [(w, X.shape[0], X.shape[1], GRID_W, GRID_H, EPOCHS,
              dt, speedup, qe, socket.gethostname())]
        )

    with open("benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved benchmark_results.json and inserted rows into ClickHouse.")


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(n)
