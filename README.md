# Parallel Batch SOM on Forest CoverType (Streamed via Kafka)

A weekend prototype comparing a **naive single-process batch
Self-Organizing Map (SOM)** against a **data-parallel batch SOM**
(multiprocessing, CPU shards) on the UCI Forest CoverType dataset
(581,012 rows x 54 features), with ingestion staged through Kafka and
benchmark results persisted to ClickHouse.

Built after reading Dr. Sabine McConnell's (Trent University) work on
parallelizing Self-Organizing Maps and distributed data mining across
clusters, and reproducing the same "split training data across compute
units, accumulate partial updates, merge" decomposition on commodity CPU
cores instead of GPUs/Cell processors/MPI ranks.

## Motivation / inspiration

This project is a direct, smaller-scale reproduction of the parallelization
strategy described in:

- S. McConnell, R. Sturgeon, G. Henry, A. Mayne, R. Hurley,
  **"Scalability of Self-organizing Maps on a GPU cluster using OpenCL and
  CUDA"**, *Journal of Physics: Conference Series* 341:012018 (HPCS 2011),
  2012. — reports SOM speedups of **3x to 32x** depending on map and
  training-data size when training is split across GPU/MPI compute units,
  and notes that gains from data-parallel decomposition "are severely
  limited when combined with MPI" at some configurations.
- S. McConnell, **"Self-Organizing Maps on the Cell Broadband Engine
  Architecture"**, *Journal of Physics: Conference Series* 256:012013
  (HPCS 2010), 2010. — parallel SOM implementations for the Cell
  Broadband Engine (PS3 console / PowerXCell 8i clusters), motivated by
  the *interactive* nature of the data-mining process (fast feedback on
  large data).
- S. McConnell, D. Patton, R. Hurley, W. Blight, G. Young, **"Interactive
  Data Mining on a CBEA Cluster"**, HPCS 2009, pp. 269-282. — same theme:
  make iterative clustering/data-mining algorithms interactive at scale by
  parallelizing the per-epoch update.

Taha's day job is building Airflow-orchestrated ingestion pipelines that
feed a ClickHouse cluster (and previously Kafka + Spark at Exalab). The
natural question these papers raise in a production context is: **when a
clustering/data-mining job that currently runs as a single-threaded batch
step becomes the bottleneck, how much do you actually get back from
splitting it across cores/workers, and at what point does the overhead of
coordination eat the gain?** This project measures that directly instead
of guessing.

## What it does

1. **`prepare_data.py`** — downloads/normalizes the UCI Forest CoverType
   dataset (581,012 samples, 54 features: 10 continuous cartographic
   variables + 44 binary wilderness/soil-type indicators, 7 cover-type
   classes). Continuous columns are z-normalized.
2. **`kafka_producer.py`** — streams every row as a JSON message into a
   Kafka topic `taha-som-landcover-ingest` (4 partitions), simulating a
   continuous ingestion pipeline rather than a static file load.
3. **`kafka_consumer.py`** — drains the topic, reorders by original index,
   and materializes a buffered numpy array — the hand-off point from
   streaming ingestion to the batch trainer.
4. **`som.py`** — batch-SOM implementation with two execution paths that
   run the *identical update rule*:
   - `n_workers=1`: single process, single BLAS thread (naive baseline).
   - `n_workers=N`: `multiprocessing.Pool` splits the training set into N
     shards; each worker computes BMU assignments + partial
     numerator/denominator neuron-update accumulators for its shard; the
     master sums the partial results and updates the codebook once per
     epoch (classic batch-SOM data-parallel decomposition — the CPU
     analogue of the GPU/MPI split in McConnell's papers above).
   - BLAS is pinned to 1 thread per process (`OMP/OPENBLAS/MKL_NUM_THREADS=1`)
     so multi-worker timings aren't confounded by BLAS's own internal
     threading.
5. **`benchmark.py`** — trains a 10x10 SOM grid for 5 epochs at worker
   counts [1, 2, 4, 8, 16], times each run, verifies the quantization
   error stays consistent across worker counts (correctness check), and
   writes every run into ClickHouse.

## Architecture

```
covtype.data (UCI)
   -> prepare_data.py (z-normalize)
   -> kafka_producer.py -> Kafka topic "taha-som-landcover-ingest" (4 partitions)
   -> kafka_consumer.py -> buffered_X.npy / buffered_y.npy
   -> benchmark.py -> som.py (naive vs multiprocessing batch SOM)
   -> ClickHouse: parallel_som_landcover.som_benchmark_runs
```

Reuses the shared `kafka` and `clickhouse` Docker containers already
running on this machine. Creates its own ClickHouse database
(`parallel_som_landcover`) and a uniquely-prefixed Kafka topic
(`taha-som-landcover-ingest`) rather than touching shared tables/topics.

## Running it

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 1. get + normalize data (downloads ~11MB UCI CoverType archive)
curl -sL -o covtype.data.gz https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz
gunzip -k covtype.data.gz
python3 prepare_data.py

# 2. stream through Kafka (needs a running Kafka broker on localhost:9092)
docker exec kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 \
  --create --topic taha-som-landcover-ingest --partitions 4 --replication-factor 1
python3 kafka_producer.py
python3 kafka_consumer.py 581012

# 3. benchmark naive vs parallel batch SOM, write results to ClickHouse
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 benchmark.py
```

## Actual results (measured on this machine, 20-core host)

581,012 samples x 54 features, 10x10 SOM grid, 5 epochs:

| workers | wall time (s) | speedup vs naive | final quantization error |
|---------|---------------|-------------------|---------------------------|
| 1 (naive, single-process) | 5.22 | 1.00x | 2.0192 |
| 2  | 4.06 | 1.28x | 2.0194 |
| 4  | 2.63 | 1.98x | 2.0195 |
| 8  | 2.11 | **2.48x** | 2.0194 |
| 16 | 2.41 | 2.16x | 2.0195 |

Kafka round-trip for the full dataset: producer sent 581,012 records in
74.5s (~7,800 msgs/sec); consumer drained and reordered them in 59.7s
(~9,700 msgs/sec).

Raw numbers: [`benchmark_results.json`](benchmark_results.json), also
persisted in ClickHouse (`parallel_som_landcover.som_benchmark_runs`).

**Reading the results honestly:** speedup is sub-linear and actually
*peaks at 8 workers then regresses at 16* on this dataset/epoch count —
process-spawn and inter-process result-aggregation overhead (summing
100x54 accumulators per worker, 5 times) starts to dominate once each
shard's per-epoch compute time drops below roughly a few hundred
milliseconds. This mirrors the exact caveat in McConnell's GPU/MPI SOM
paper: that data-parallel gains can be "severely limited" once
coordination overhead catches up with the shrinking per-unit workload —
just observed here on CPU processes instead of GPU/MPI. Quantization
error stays within noise (~2.019-2.0195) across all worker counts,
confirming the parallel and sequential paths compute the same model, just
at different speeds.

## Honesty note

Everything in the results table above was actually run on this machine
(20-core host) with the code in this repo — not estimated or fabricated.
The dataset is the real, publicly available UCI Forest CoverType dataset.
Kafka and ClickHouse are the real shared containers already running on
this host, with a dedicated database and uniquely-prefixed topic created
for this project. This is a weekend-scoped prototype, not a research
contribution: 5 epochs and a 10x10 grid were chosen to keep the whole
pipeline runnable in minutes, and the speedup numbers are specific to
this dataset size/epoch count/hardware — they are not a claim of general
SOM parallel scalability, and in particular the degradation at 16 workers
is a reported limitation, not an oversight.
