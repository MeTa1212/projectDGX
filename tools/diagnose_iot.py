"""Quantify repeated benign inputs without changing model selection or the split."""
import json
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import load_config, shared_dir
from shared.data import load_split
from shared.model import load_checkpoint
from shared.schema import UNIFIED_CLASSES
from tools.prepare_full import keys


def diagnose():
    cfg = load_config("federated_artifacts/full/config.yaml")
    base = shared_dir(cfg) / "optimization"
    X, y = load_split(cfg, "iot", "test")
    hashes = []
    for i in range(0, len(y), 65536):
        rows = np.asarray(X[i:i+65536])
        hashes.append(keys(rows[y[i:i+65536] == 0]))
    ids = np.concatenate(hashes)
    vals, counts = np.unique(ids, return_counts=True)
    winner = vals[counts.argmax()]
    # Confirm exact vector equality before attributing any false positives.
    pos = np.flatnonzero(y == 0)[np.argmax(ids == winner)]
    example = np.array(X[pos])
    copies = sum(int(np.sum(np.all(X[i:i+65536] == example, axis=1) & (y[i:i+65536] == 0)))
                 for i in range(0,len(y),65536))
    assert copies == counts.max()
    result = dict(benign_test_rows=len(ids), most_frequent_benign_input_rows=copies)
    scores = json.loads((base / "test.json").read_text())["iot"]
    for name, file in [("fedavg","fedavg/global.pt"),("selected","selected/iot.pt")]:
        model,_ = load_checkpoint(base / file,cfg)
        model.eval().to("cuda")
        with torch.no_grad():
            pred = model(torch.from_numpy(example).repeat(256,1).to("cuda")).argmax(1).cpu().numpy()
        assert np.all(pred == pred[0])
        fp = round(scores[name]["fpr"]*len(ids))
        result[name] = dict(label=UNIFIED_CLASSES[pred[0]], false_positives=fp,
                           from_repeated_input=copies if pred[0] else 0)
    print(result)
    (base/"iot_diagnostic.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    diagnose()
