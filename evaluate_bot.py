"""Evaluate the frozen IoT policy and FedAvg on UQ's NF-BoT-IoT-v2 archive."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.refiner import CONFIG, NODES, Refiner, decide, digest, load_config, shared_dir
from predict_refined import transform
from shared.data import load_split
from shared.metrics import from_confusion
from shared.schema import FEATURES, N_CLASSES
from tools.prepare_full import keys

# Theft has no canonical class. Keep it as an extra true row, never a prediction.
LABELS = {"Benign": 0, "DoS": 1, "DDoS": 1, "Reconnaissance": 2, "Theft": N_CLASSES}
EXPECTED = {"Benign": 135037, "DoS": 16673183, "DDoS": 18331847,
            "Reconnaissance": 2620999, "Theft": 2431}
BLOCK = 131072


def prior_inputs(cfg):
    prior = np.empty(0, dtype=np.uint64)
    for node in NODES:
        for split in ("train", "val", "test"):
            data, _ = load_split(cfg, node, split)
            hashes = np.empty(len(data), dtype=np.uint64)
            for i in range(0, len(data), BLOCK):
                hashes[i:i+BLOCK] = keys(data[i:i+BLOCK])
            prior = np.union1d(prior, hashes)
        print(node, len(prior), "cumulative distinct fingerprints", flush=True)
    return prior


def unseen_mask(x, prior):
    x[x == 0] = 0
    hashes = keys(x)
    pos = np.searchsorted(prior, hashes)
    return prior[np.minimum(pos, len(prior)-1)] != hashes


def summarize(cm):
    attacks = int(cm[1:].sum())
    benign = int(cm[0].sum())
    missed = int(cm[1:, 0].sum())
    false = int(cm[0, 1:].sum())
    theft = int(cm[-1].sum())
    return dict(flows=attacks+benign, attacks=attacks, missed=missed, false_alarms=false,
                detection=1-missed/attacks if attacks else None,
                fpr=false/benign if benign else None, theft=theft,
                theft_alerts=int(cm[-1, 1:].sum()),
                mapped_classes=from_confusion(cm[:-1]) if cm[:-1].sum() else None)


def evaluate(archive, cfg, prior):
    base = shared_dir(cfg)
    ref = Refiner(cfg, "iot")
    path = base / "refinement" / "iot_policy.json"
    policy = json.loads(path.read_text())
    ref.validate_policy(policy)
    scaler = json.loads((base / "global_scaler.json").read_text())
    matrices = {group: {model: np.zeros((N_CLASSES+1, N_CLASSES), dtype=np.int64)
                        for model in ("fedavg", "refined")} for group in ("all", "unseen")}
    counts = dict.fromkeys(EXPECTED, 0)
    with zipfile.ZipFile(archive) as z:
        member, = [name for name in z.namelist() if Path(name).name == "NF-BoT-IoT-v2.csv"]
        with z.open(member) as stream, pd.read_csv(
                stream, usecols=FEATURES+["Attack", "Label"], chunksize=BLOCK,
                low_memory=False) as chunks:
            for i, frame in enumerate(chunks):
                for label, count in frame["Attack"].value_counts(dropna=False).items():
                    counts[label] += int(count)
                truth = frame["Attack"].map(LABELS).to_numpy(dtype=np.int64)
                if not np.array_equal(truth != 0, frame["Label"].to_numpy()):
                    raise ValueError("Inconsistent binary labels")
                x = transform(frame, scaler)
                novel = unseen_mask(x, prior)
                local, shared = ref.logits(x)
                preds = {"fedavg": shared.argmax(1), "refined": decide(local, shared, ref.classes, policy)}
                for model, pred in preds.items():
                    np.add.at(matrices["all"][model], (truth, pred), 1)
                    np.add.at(matrices["unseen"][model], (truth[novel], pred[novel]), 1)
                if i % 20 == 0:
                    print(sum(counts.values()), "flows scored", flush=True)
    if counts != EXPECTED:
        raise ValueError(f"Unexpected source counts {counts}")
    report = dict(dataset="NF-BoT-IoT-v2", counts=counts, identity=ref.identity,
                  policy_sha256=digest(path), prior_fingerprints=len(prior))
    for group, models in matrices.items():
        report[group] = {model: summarize(cm) for model, cm in models.items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)
    report = evaluate(args.archive, cfg, prior_inputs(cfg))
    with args.archive.open("rb") as file:
        report["archive_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
