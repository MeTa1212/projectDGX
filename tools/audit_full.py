"""Re-read the final model inputs to audit counts and cross-split overlap."""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import NODES, load_config, shared_dir
from shared.data import load_split
from tools.prepare_full import keys, CHUNK, SPLITS, WIDTH


def audit(cfg):
    out = shared_dir(cfg)
    info = json.loads((out / "data_report.json").read_text())
    total = sum(site["rows"] for site in info.values())
    report = {"source_rows": total}
    sums, squares = np.zeros(WIDTH), np.zeros(WIDTH)
    used, excluded = 0, 0
    prior = np.empty(0, dtype=np.uint64)
    for split in SPLITS:
        arrays = []
        for node in NODES:
            X, y = load_split(cfg, node, split)
            expected = info[node]["splits"][split]
            if len(y) != expected["rows"]:
                raise ValueError("unexpected number of rows")
            used += len(y)
            excluded += expected["excluded_collisions"]
            for i in range(0, len(X), CHUNK):
                block = np.asarray(X[i:i+CHUNK])
                if not np.isfinite(block).all():
                    raise ValueError("non-finite features")
                arrays.append(keys(block))
                if split == "train":
                    sums += block.sum(axis=0, dtype=float)
                    squares += np.square(block, dtype=float).sum(axis=0)
        hashes = np.concatenate(arrays)
        arrays.clear()
        unique = np.unique(hashes)
        overlap = int(np.intersect1d(prior, unique, assume_unique=True).size)
        if overlap:
            raise ValueError(f"{overlap} repeated model inputs across splits")
        report[split] = dict(rows=len(hashes), distinct_fingerprints=len(unique), overlap_with_previous=overlap)
        prior = np.concatenate([prior, unique])
        print(split, report[split], flush=True)
    n = report["train"]["rows"]
    std = np.sqrt(np.maximum(squares/n - (sums/n)**2, 0))
    mean_error = float(np.max(np.abs(sums/n)))
    std_error = float(np.max(np.abs(std[std>1e-4]-1)))
    if mean_error > .001 or std_error > .001 or total != used + excluded:
        raise ValueError((mean_error, std_error, total, used, excluded))
    report.update(used=used, excluded=excluded, max_abs_train_mean=mean_error, max_train_std_error=std_error)
    (out/"split_audit.json").write_text(json.dumps(report, indent=2))
    print("Full input audit passed", report)


if __name__ == "__main__":
    audit(load_config("federated_artifacts/full/config.yaml"))
