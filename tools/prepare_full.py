"""Prepare memory-mapped full splits and verify the data contract before training."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import NODES, ROOT
from shared.schema import FEATURES, UNIFIED_CLASSES

WIDTH = len(FEATURES)
CHUNK = 100000
SPLITS = ("train", "val", "test")


def keys(X):
    # A shared hash across clients catches identical model inputs after float32 rounding.
    return np.fromiter((int.from_bytes(hashlib.blake2b(row, digest_size=8).digest(), "little")
                        for row in X), dtype=np.uint64, count=len(X))


def prepare(cache, out):
    cfg = yaml.safe_load((ROOT / "federated_config.yaml").read_text())
    cfg.update(device="cuda", storage="mapped", seed=42)
    cfg["paths"]["shared_dir"] = "."
    cfg["federated"].update(rounds=10, local_epochs=1, batch_size=16384, server_address="127.0.0.1:18085")
    info = {n: json.loads((cache / n / "scan.json").read_text()) for n in NODES}
    for node, site in info.items():
        if site["features"] != FEATURES or site["classes"] != UNIFIED_CLASSES:
            raise ValueError(node + " schema mismatch")
        if sum(map(sum, site["counts"].values())) != site["rows"]:
            raise ValueError("missing rows")
        source = ROOT / (node + "_node/data/raw") / site["source"][0]
        if [source.stat().st_size, source.stat().st_mtime_ns] != site["source"][1:]:
            raise ValueError(node + " CSV has changed")
        cfg["nodes"][node] = dict(label=cfg["nodes"][node]["label"],
                                  global_dir=str(cache / node), processed_dir=str(cache / node),
                                  artifacts_dir=str(out / "standalone"))
    size = sum(sum(v["counts"]["train"]) for v in info.values())
    mean = sum(np.array(v["sums"]) for v in info.values()) / size
    var = sum(np.array(v["squares"]) for v in info.values()) / size - mean**2
    scale = np.sqrt(np.maximum(var, 0))
    scale[scale < 1e-10] = 1
    stats = dict(mean=mean.tolist(), scale=scale.tolist(), n_total=size, features=FEATURES)
    out.mkdir(exist_ok=True, parents=True)
    (out / "global_scaler.json").write_text(json.dumps(stats, indent=2))
    prior = np.empty(0, dtype=np.uint64)
    report = {n: dict(source=info[n]["source"][0], rows=info[n]["rows"],
                      nonfinite_replaced=info[n]["nonfinite_replaced"], splits={}) for n in NODES}
    rng = np.random.default_rng(cfg["seed"])
    for split in SPLITS:
        fingerprints = []
        for node in NODES:
            folder = cache / node
            X = np.memmap(folder / (split+".logf32"), mode="r", dtype="<f4").reshape(-1, WIDTH)
            y = np.memmap(folder / (split+".u8"), mode="r", dtype="u1")
            if len(X) != len(y) or np.bincount(y, minlength=10).tolist() != info[node]["counts"][split]:
                raise ValueError("invalid intermediate arrays")
            counts = np.zeros(len(UNIFIED_CLASSES), dtype=np.int64)
            shards = 48 if split == "train" else 1
            with TemporaryDirectory(dir=folder) as tmp:
                # Distribute traffic from all time periods across training shards.
                paths = [Path(tmp) / str(i) for i in range(shards)]
                for start in range(0, len(y), CHUNK):
                    z = np.ascontiguousarray((X[start:start+CHUNK] - mean) / scale, dtype="<f4")
                    z[z == 0] = 0
                    if not np.isfinite(z).all():
                        raise ValueError("non-finite model inputs")
                    target = y[start:start+CHUNK]
                    h = keys(z)
                    if prior.size:
                        idx = np.searchsorted(prior, h)
                        keep = prior[np.minimum(idx, len(prior)-1)] != h
                        z, target, h = z[keep], target[keep], h[keep]
                    if split != "test":
                        fingerprints.append(h)
                    counts += np.bincount(target, minlength=10)
                    rows = np.column_stack((z, target))
                    if shards > 1:
                        rows = rows[rng.permutation(len(rows))]
                    for part, path in zip(np.array_split(rows, shards), paths):
                        with path.open("ab") as f:
                            part.tofile(f)
                with (folder / (split+".f32")).open("wb") as fx, (folder / (split+".labels")).open("wb") as fy:
                    for path in paths:
                        with path.open("rb") as f:
                            while True:
                                block = np.fromfile(f, dtype="<f4", count=CHUNK*(WIDTH+1)).reshape(-1, WIDTH+1)
                                if not len(block):
                                    break
                                np.ascontiguousarray(block[:, :-1]).tofile(fx)
                                block[:, -1].astype("u1").tofile(fy)
            result = dict(rows=int(counts.sum()), excluded_collisions=int(len(y)-counts.sum()),
                          counts=dict(zip(UNIFIED_CLASSES, counts.tolist())))
            report[node]["splits"][split] = result
            print(node, split, result, flush=True)
            del X, y
        if fingerprints:
            prior = np.unique(np.concatenate([prior, *fingerprints]))
    (out / "data_report.json").write_text(json.dumps(report, indent=2))
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("Full data ready", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT/"federated_artifacts/full")
    args = parser.parse_args()
    prepare(args.cache.resolve(), args.out.resolve())
