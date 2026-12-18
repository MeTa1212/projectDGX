"""Validate on-disk counts, training schema and model I/O on each full split."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import NODES, load_config, shared_dir, node_dirs
from shared.data import load_split
from shared.model import initial_model, build_model, state_signature
from shared.schema import FEATURES, UNIFIED_CLASSES


def check(cfg):
    base = shared_dir(cfg)
    report = json.loads((base/"data_report.json").read_text())
    scale = json.loads((base/"global_scaler.json").read_text())
    if scale["features"] != FEATURES or not np.all(np.array(scale["scale"]) > 0):
        raise ValueError("invalid global scaler")
    reference = initial_model(cfg)
    device = cfg["device"]
    nodes = {}
    for name in NODES:
        meta = json.loads((node_dirs(cfg, name)["global_dir"]/"scan.json").read_text())
        if meta["features"] != FEATURES or meta["classes"] != UNIFIED_CLASSES:
            raise ValueError("schema drift")
        model = build_model(cfg)
        model.load_state_dict(reference.state_dict(), strict=True)
        if state_signature(model) != state_signature(reference):
            raise ValueError("model signature mismatch")
        model.to(device).eval()
        counts = {}
        for split, record in report[name]["splits"].items():
            X, y = load_split(cfg, name, split)
            counts[split] = dict(zip(UNIFIED_CLASSES, np.bincount(y, minlength=10).tolist()))
            if len(y) != record["rows"] or counts[split] != record["counts"]:
                raise ValueError("count mismatch")
            with torch.no_grad():
                logits = model(torch.from_numpy(X[:64]).to(device))
            if logits.shape[1] != len(UNIFIED_CLASSES) or not torch.isfinite(logits).all():
                raise ValueError("bad predictions")
        if sum(v["rows"]+v["excluded_collisions"] for v in report[name]["splits"].values()) != meta["rows"]:
            raise ValueError("missing examples")
        nodes[name] = {"info": {"classes_present": counts}}
        print(name, "passed", sum(counts["train"].values()), "training records", device)
    if scale["n_total"] != sum(sum(site["info"]["classes_present"]["train"].values()) for site in nodes.values()):
        raise ValueError("training count mismatch")
    (base/"compat_report.json").write_text(json.dumps(dict(all_passed=True, nodes=nodes), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    check(load_config(p.parse_args().config))
