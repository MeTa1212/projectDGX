"""Evaluate the trained MLP once on the test set (and on the held-out attack, if any).

    python src/evaluate.py --config config.yaml
"""
import json
import time

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from model import build_model
from train import predict
from utils import compute_metrics, ensure_dir, holdout_detection_rate, load_config, make_targets, parse_args


def main():
    cfg = load_config(parse_args().config)
    art = ensure_dir(cfg["paths"]["artifacts_dir"])
    proc = cfg["paths"]["processed_dir"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(art / "model.pt", map_location="cpu")
    model = build_model(ckpt).to(device)
    classes, task = ckpt["classes"], ckpt["task"]

    te = np.load(f"{proc}/test.npz")
    X, y = torch.from_numpy(te["X"]), make_targets(te["y"], task)
    pred = predict(model, X, device)
    m = compute_metrics(y, pred, classes)

    present = sorted(int(c) for c in np.unique(y))
    cm = confusion_matrix(y, pred, labels=present)
    print(f"macro-F1 {m['macro_f1']:.4f}   accuracy {m['accuracy']:.4f}   "
          f"FPR {m['false_positive_rate']:.4f}   attack detection {m['attack_detection_rate']:.4f}")
    print("per-class recall:")
    for k, v in m["per_class_recall"].items():
        print(f"  {k:18s} {v:.4f}")
    print("\nconfusion matrix (rows = true, cols = predicted), classes:", [classes[c] for c in present])
    print(cm)

    # speed: time to classify 10,000 flows in one batch
    sample = X[:10000]
    predict(model, sample, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    predict(model, sample, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    m["inference_microseconds_per_flow"] = (time.perf_counter() - t0) / len(sample) * 1e6
    print(f"\ninference: {m['inference_microseconds_per_flow']:.2f} microseconds per flow (batched)")

    try:
        ho = np.load(f"{proc}/holdout.npz")
        m["unseen_attack_detection_rate"] = holdout_detection_rate(predict(model, torch.from_numpy(ho["X"]), device))
        print(f"unseen-attack detection rate ({cfg['data']['holdout_attack']}): {m['unseen_attack_detection_rate']:.4f}")
    except FileNotFoundError:
        pass

    m["confusion_matrix"] = {"labels": [classes[c] for c in present], "matrix": cm.tolist()}
    (art / "metrics.json").write_text(json.dumps(m, indent=2))
    print(f"saved {art / 'metrics.json'}")


if __name__ == "__main__":
    main()
