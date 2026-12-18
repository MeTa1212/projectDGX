"""Give every client the SAME input scaling, without touching raw data or re-reading the big CSVs.

    python tools/make_global_scaler.py [--config federated_config.yaml]

Why: each node fitted its own StandardScaler. If two clients scale the same feature differently, the
same weight means different things at each client and averaging weights becomes meaningless.

How: each node's scaler already stores mean, variance and sample count of its (log-transformed) training
data. Those summary numbers are combined exactly (law of total variance):
    N      = sum_i n_i
    mean_g = sum_i n_i * mean_i / N
    var_g  = sum_i n_i * (var_i + mean_i^2) / N - mean_g^2
Each node's processed arrays are then converted to the global scale with an exact affine map:
    X_global = (X_local * scale_i + mean_i - mean_g) / scale_g
Only these summary statistics (per-feature mean, variance, count) are shared. Document that in your threat model.
Output: <node>/data/processed_global/*.npz and federated_artifacts/global_scaler.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np

from shared.config import NODES, load_config, node_dirs, shared_dir
from shared.schema import N_FEATURES


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="federated_config.yaml")
    cfg = load_config(p.parse_args().config)

    stats = {}
    for node in NODES:
        sc = joblib.load(node_dirs(cfg, node)["artifacts_dir"] / "scaler.joblib")
        if sc.mean_.shape[0] != N_FEATURES:
            raise SystemExit(f"{node}: scaler has {sc.mean_.shape[0]} features, expected {N_FEATURES}")
        stats[node] = {"n": float(np.max(np.asarray(sc.n_samples_seen_))),
                       "mean": np.asarray(sc.mean_, dtype=np.float64),
                       "var": np.asarray(sc.var_, dtype=np.float64),
                       "scale": np.asarray(sc.scale_, dtype=np.float64)}

    N = sum(s["n"] for s in stats.values())
    mean_g = sum(s["n"] * s["mean"] for s in stats.values()) / N
    var_g = sum(s["n"] * (s["var"] + s["mean"] ** 2) for s in stats.values()) / N - mean_g ** 2
    var_g = np.maximum(var_g, 0.0)
    scale_g = np.sqrt(var_g)
    scale_g[scale_g < 1e-12] = 1.0                    # constant features: avoid divide by zero (same rule as sklearn)

    print(f"global scaler from {len(NODES)} nodes, {int(N):,} training rows in total")
    CHUNK = 500_000                                   # convert in chunks so big arrays do not need float64 copies
    acc_n, acc_sum, acc_sq = 0, np.zeros(N_FEATURES), np.zeros(N_FEATURES)
    for node in NODES:
        s = stats[node]
        src, dst = node_dirs(cfg, node)["processed_dir"], node_dirs(cfg, node)["global_dir"]
        dst.mkdir(parents=True, exist_ok=True)
        for split in ("train", "val", "test"):
            a = np.load(src / f"{split}.npz")
            X, y = a["X"], a["y"]
            Xg = np.empty(X.shape, dtype=np.float32)
            for i in range(0, len(X), CHUNK):
                Xg[i:i + CHUNK] = (X[i:i + CHUNK].astype(np.float64) * s["scale"] + s["mean"] - mean_g) / scale_g
                if split == "train":
                    c = Xg[i:i + CHUNK].astype(np.float64)
                    acc_n += len(c); acc_sum += c.sum(0); acc_sq += (c ** 2).sum(0)
            np.savez(dst / f"{split}.npz", X=Xg, y=y)
        print(f"  {node:7s} -> {dst}")

    # sanity check: the pooled converted training data must have mean 0 and std 1 for every feature
    pooled_mean = acc_sum / acc_n
    pooled_std = np.sqrt(np.maximum(acc_sq / acc_n - pooled_mean ** 2, 0))
    m_err, s_err = np.abs(pooled_mean).max(), np.abs(pooled_std[scale_g != 1.0] - 1.0).max()
    print(f"check: pooled train data after conversion: max |mean| = {m_err:.2e}, max |std-1| = {s_err:.2e}")
    if m_err > 1e-3 or s_err > 1e-3:
        raise SystemExit("global scaling check FAILED (pooled data is not standardized)")

    out = shared_dir(cfg) / "global_scaler.json"
    out.write_text(json.dumps({
        "note": "per-feature global mean and scale of log-transformed training data, combined from node summaries",
        "n_total": N, "per_node_n": {n: stats[n]["n"] for n in NODES},
        "mean": mean_g.tolist(), "scale": scale_g.tolist()}, indent=2))
    print(f"saved {out}\nOK")


if __name__ == "__main__":
    main()
