"""Local pilot audit for repeated feature vectors, independent of labels."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import node_dirs, load_config, NODES, shared_dir
from shared.data import load_split


def check(cfg):
    splits = ("train", "val", "test")
    seen = {s: set() for s in splits}
    report = {}
    # Prefer earlier splits on exact float32 collisions. Training never changes.
    prior = set()
    for split in splits:
        for n in NODES:
            report.setdefault(n, {})
            X, y = load_split(cfg, n, split)
            X[X == 0] = 0
            if cfg.get("pilot_prune_collisions") and split != "train":
                keep = np.fromiter((bytes(row) not in prior for row in X), dtype=bool)
                if not keep.all():
                    report[n][split + "_removed"] = int((~keep).sum())
                    X, y = X[keep], y[keep]
                    np.savez(node_dirs(cfg, n)["global_dir"] / (split + ".npz"), X=X, y=y)
            seen[split].update(map(bytes, X))
            report[n][split] = len(y)
        prior.update(seen[split])
    overlap = {s+"_"+t: len(seen[s] & seen[t]) for i, s in enumerate(splits) for t in splits[i+1:]}
    report["exact_global_feature_overlap"] = overlap
    print(report)
    (shared_dir(cfg) / "split_audit.json").write_text(json.dumps(report, indent=2))
    if any(overlap.values()):
        raise SystemExit("overlapping feature rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="pilot.yaml")
    check(load_config(parser.parse_args().config))
