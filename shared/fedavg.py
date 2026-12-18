"""Reference FedAvg: sample-count weighted average of parameter lists.

    W_{t+1} = sum_i (n_i / sum_j n_j) * W_i^{t+1}

n_i is the number of training examples the client used in that round.
Used by the in-process runner and as the reference to cross-check the Flower server.
"""
import numpy as np


def weighted_average(results):
    """results: list of (list_of_numpy_arrays, n_examples). Returns list of arrays (original dtype)."""
    if not results:
        raise ValueError("no client results to aggregate")
    total = float(sum(n for _, n in results))
    if total <= 0:
        raise ValueError("total number of examples must be positive")
    first = results[0][0]
    acc = [np.zeros(a.shape, dtype=np.float64) for a in first]
    for params, n in results:
        if len(params) != len(first):
            raise ValueError("clients returned different numbers of parameter arrays")
        for k, (a, ref) in enumerate(zip(params, first)):
            if a.shape != ref.shape:
                raise ValueError(f"shape mismatch at parameter {k}: {a.shape} vs {ref.shape}")
            acc[k] += a.astype(np.float64) * (n / total)
    return [a.astype(r.dtype) for a, r in zip(acc, first)]


def aggregation_weights(ns):
    total = float(sum(ns))
    return [n / total for n in ns]
