"""Scan every CSV row in bounded chunks. No class caps or subsampling."""
import argparse
import hashlib
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bank_node.src.utils import map_label
from shared.config import NODES, ROOT
from shared.schema import FEATURES, CLASS_INDEX, UNIFIED_CLASSES

SPLITS = ["train", "val", "test"]
CHUNK = 100000


def groups(X):
    # Use the same deterministic, label-independent grouping at all sites.
    salt = (42).to_bytes(8, "little")
    def bucket(row):
        digest = hashlib.blake2b(row, digest_size=8, salt=salt).digest()
        return int.from_bytes(digest, "little")
    values = np.fromiter(map(bucket, X), dtype=np.uint64, count=len(X))
    u = values.astype(float) / 2**64
    return np.where(u < .15, 2, np.where(u < .30, 1, 0))


def scan(node, folder):
    folder.mkdir(exist_ok=True, parents=True)
    source, = (ROOT / (node + "_node") / "data/raw").glob("NF-*.csv")
    report = folder / "scan.json"
    stamp = [source.name, source.stat().st_size, source.stat().st_mtime_ns]
    if report.exists():
        result = json.loads(report.read_text())
        if result["source"] != stamp:
            raise ValueError("Source changed. Use a new cache directory.")
        return result
    counts = np.zeros((3, len(UNIFIED_CLASSES)), dtype=np.int64)
    sums = np.zeros(len(FEATURES))
    squares = sums.copy()
    rows = replaced = 0
    with ExitStack() as stack:
        streams = [[stack.enter_context((folder / (s + suffix)).open("wb"))
                    for suffix in (".logf32", ".u8")] for s in SPLITS]
        for df in pd.read_csv(source, chunksize=CHUNK, usecols=FEATURES + ["Attack"], low_memory=False):
            names = df["Attack"].unique()
            labels = {name: CLASS_INDEX[map_label(name)] for name in names}
            y = df["Attack"].map(labels).to_numpy(dtype=np.uint8)
            raw = df[FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64, copy=True)
            bad = ~np.isfinite(raw)
            replaced += int(bad.sum())
            raw[bad] = 0
            X = np.ascontiguousarray(np.sign(raw) * np.log1p(np.abs(raw)), dtype="<f4")
            X[X == 0] = 0
            split = groups(X)
            for i, (fx, fy) in enumerate(streams):
                mask = split == i
                features, target = X[mask], y[mask]
                features.tofile(fx)
                target.tofile(fy)
                counts[i] += np.bincount(target, minlength=len(UNIFIED_CLASSES))
                if i == 0:
                    sums += features.sum(axis=0, dtype=float)
                    squares += np.square(features, dtype=float).sum(axis=0)
            rows += len(df)
            if rows % 1000000 == 0:
                print(node, rows, flush=True)
    if counts.sum() != rows:
        raise ValueError("incomplete scan")
    result = dict(source=stamp, rows=rows, nonfinite_replaced=replaced,
                  counts=dict(zip(SPLITS, counts.tolist())), sums=sums.tolist(), squares=squares.tolist(),
                  features=FEATURES, classes=UNIFIED_CLASSES)
    report.write_text(json.dumps(result, indent=2))
    print(node, rows, counts.sum(axis=1), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    root = p.parse_args().cache
    for n in NODES:
        scan(n, root / n)
