"""Compare frozen FedAvg and refined predictions on a labeled NetFlow CSV."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bank_node.src.utils import map_label
from experiments.refiner import CONFIG, NODES, Refiner, decide, digest, load_config, shared_dir
from predict_refined import transform
from shared.metrics import from_confusion
from shared.schema import CLASS_INDEX, N_CLASSES


def targets(frame):
    if "ATTACK" not in frame:
        raise ValueError("Expected an Attack column with attack names, not binary labels")
    names = frame["ATTACK"].astype(str).str.strip()
    codes = {}
    for name in names.unique():
        label = name if name in CLASS_INDEX else map_label(name)
        if label not in CLASS_INDEX:
            raise ValueError(f"Unmapped Attack value {name!r}")
        codes[name] = CLASS_INDEX[label]
    return names.map(codes).to_numpy(dtype=np.int64)


def compare(chunks, ref, policy, scaler):
    ref.validate_policy(policy)
    matrices = {key: np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
                for key in ("fedavg", "refined")}
    for frame in chunks:
        if frame.empty:
            continue
        features = transform(frame, scaler)
        truth = targets(frame)
        local, shared = ref.logits(features)
        predictions = decide(local, shared, ref.classes, policy)
        np.add.at(matrices["fedavg"], (truth, shared.argmax(1)), 1)
        np.add.at(matrices["refined"], (truth, predictions), 1)
    if not matrices["fedavg"].sum():
        raise ValueError("No flows found")
    return {key: dict(from_confusion(cm), false_alarms=int(cm[0, 1:].sum()),
                      missed_attacks=int(cm[1:, 0].sum()))
            for key, cm in matrices.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node", choices=NODES)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)
    base = shared_dir(cfg)
    ref = Refiner(cfg, args.node)
    path = base / "refinement" / f"{args.node}_policy.json"
    policy = json.loads(path.read_text())
    scaler = json.loads((base / "global_scaler.json").read_text())
    report = dict(identity=ref.identity, policy_sha256=digest(path), source=args.input.name,
                  independence="unverified")
    with pd.read_csv(args.input, chunksize=32768, low_memory=False) as chunks:
        report.update(compare(chunks, ref, policy, scaler))
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
    for key in ("fedavg", "refined"):
        m = report[key]
        print(args.node, key, m["n"], "flows,", m["false_alarms"], "false alarms,",
              m["missed_attacks"], "missed attacks")


if __name__ == "__main__":
    main()
