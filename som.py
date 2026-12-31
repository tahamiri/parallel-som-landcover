"""Batch Self-Organizing Map (SOM) with two execution modes:

  * naive: single process, pure-numpy, one BLAS thread — the sequential
    baseline a lone analyst would write first.
  * parallel: the *same* batch-SOM update rule, but the training set is
    sharded across worker processes (multiprocessing.Pool). Each worker
    computes partial numerator/denominator accumulators for its shard;
    the master sums them and updates the codebook once per epoch.

This data-parallel split (partition training samples across independent
compute units, reduce partial sums, repeat per epoch) is the same
decomposition used in McConnell's GPU/MPI SOM papers (Cell/GPU clusters),
just realised with CPU processes instead of GPU kernels / MPI ranks.

Both modes run the IDENTICAL math, so results (quantization error) should
match up to floating point order; only wall-clock time should differ.
"""
import os

# Force single-threaded BLAS per process so multi-worker parallel runs are
# apples-to-apples with the naive single-core baseline (no oversubscription).
# Must be set BEFORE numpy is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time
import numpy as np
from multiprocessing import Pool


def init_codebook(n_neurons, n_features, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, size=(n_neurons, n_features)).astype(np.float32)


def grid_coords(grid_w, grid_h):
    xs, ys = np.meshgrid(np.arange(grid_w), np.arange(grid_h))
    return np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)


def neighborhood_matrix(coords, sigma):
    # (n_neurons, n_neurons) gaussian neighborhood weight between every pair
    d2 = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2)
    return np.exp(-d2 / (2 * sigma ** 2)).astype(np.float32)


def _shard_accumulate(args):
    """Worker function: BMU assignment + partial accumulators for one shard."""
    X_shard, codebook, neigh = args
    # distances via expansion (avoids materializing an (n, m, f) tensor):
    # ||x-c||^2 = ||x||^2 + ||c||^2 - 2 x.c
    x2 = np.einsum("ij,ij->i", X_shard, X_shard)[:, None]
    c2 = np.einsum("ij,ij->i", codebook, codebook)[None, :]
    d2 = x2 + c2 - 2.0 * (X_shard @ codebook.T)       # (n_shard, n_neurons)
    np.maximum(d2, 0, out=d2)
    bmu = np.argmin(d2, axis=1)                      # (n_shard,)
    W = neigh[bmu]                                    # (n_shard, n_neurons) weights per sample
    numer = W.T @ X_shard                             # (n_neurons, n_features)
    denom = W.sum(axis=0)                             # (n_neurons,)
    qe_sum = float(np.sqrt(d2[np.arange(len(bmu)), bmu]).sum())
    return numer, denom, qe_sum, len(bmu)


def train_batch_som(X, grid_w=10, grid_h=10, epochs=5, sigma_start=3.0,
                     sigma_end=0.5, n_workers=1, seed=42, pool=None):
    """Train a batch SOM. n_workers=1 -> sequential path (no Pool overhead).
    Returns (codebook, history) where history has per-epoch quantization error."""
    n_neurons = grid_w * grid_h
    n_features = X.shape[1]
    codebook = init_codebook(n_neurons, n_features, seed)
    coords = grid_coords(grid_w, grid_h)
    history = []

    owns_pool = pool is None and n_workers > 1
    if owns_pool:
        pool = Pool(n_workers)

    try:
        for epoch in range(epochs):
            sigma = sigma_start * (sigma_end / sigma_start) ** (epoch / max(epochs - 1, 1))
            neigh = neighborhood_matrix(coords, sigma)

            if n_workers <= 1:
                numer, denom, qe_sum, n = _shard_accumulate((X, codebook, neigh))
            else:
                shards = np.array_split(X, n_workers)
                args = [(s, codebook, neigh) for s in shards]
                results = pool.map(_shard_accumulate, args)
                numer = sum(r[0] for r in results)
                denom = sum(r[1] for r in results)
                qe_sum = sum(r[2] for r in results)
                n = sum(r[3] for r in results)

            codebook = numer / np.maximum(denom[:, None], 1e-9)
            qe = qe_sum / n
            history.append({"epoch": epoch, "sigma": round(sigma, 3), "quantization_error": qe})
    finally:
        if owns_pool:
            pool.close()
            pool.join()

    return codebook, history


def quantization_error(X, codebook):
    d2 = ((X[:, None, :] - codebook[None, :, :]) ** 2).sum(axis=2)
    return float(np.sqrt(d2.min(axis=1)).mean())
