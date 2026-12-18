"""Select a model and benign logit adjustment per site using validation only."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.optimize_full import CONFIG, STRATEGIES
from shared.config import NODES, load_config, shared_dir
from shared.data import load_split
from shared.metrics import evaluate_arrays, from_confusion
from shared.model import get_parameters, load_checkpoint, save_checkpoint
from shared.schema import N_CLASSES

OFFSETS = np.arange(-16, 16.01, .25)
MAX_FPR = .01


def histograms(y, margins, attacks, offsets):
    # A strict inequality sends ties to class 0, matching argmax.
    bucket = np.searchsorted(offsets, margins, side="left")
    codes = (bucket * N_CLASSES + y.astype(np.int64)) * N_CLASSES + attacks
    shape = (len(offsets) + 1, N_CLASSES, N_CLASSES)
    return np.bincount(codes, minlength=int(np.prod(shape))).reshape(shape)


def sweep(hist):
    rejected = np.cumsum(hist, axis=0)[:-1]
    matrices = hist.sum(axis=0) - rejected
    matrices[:, :, 0] += rejected.sum(axis=2)
    return matrices


@torch.no_grad()
def validation_curve(model, X, y, device, offsets=OFFSETS):
    model.eval().to(device)
    hist = np.zeros((len(offsets)+1, N_CLASSES, N_CLASSES), dtype=np.int64)
    for start in range(0, len(y), 32768):
        stop = start + 32768
        logits = model(torch.from_numpy(X[start:stop]).to(device))
        best, index = logits[:,1:].max(1)
        margins = (best - logits[:,0]).cpu().numpy()
        if not np.isfinite(margins).all():
            raise ValueError("invalid margin")
        hist += histograms(y[start:stop], margins, index.cpu().numpy()+1, offsets)
    for offset, cm in zip(offsets, sweep(hist)):
        metrics = from_confusion(cm, 0.)
        yield dict(offset=float(offset), **{k:metrics[k] for k in ("macro_f1","attack_detection_rate","fpr")})


def quality(m):
    a, b = m["macro_f1"], m["attack_detection_rate"]
    return (2*a*b/max(a+b, 1e-15), -m["fpr"], -abs(m["offset"]))


def select(cfg):
    base = shared_dir(cfg) / "optimization"
    selected = base / "selected"
    selected.mkdir(exist_ok=True)
    decisions = {}
    for node in NODES:
        X, y = load_split(cfg, node, "val")
        candidates = []
        for method in STRATEGIES:
            for role in ("global", node):
                filename = f"{method}/{role}.pt"
                model, _ = load_checkpoint(base / filename, cfg)
                for record in validation_curve(model, X, y, cfg["device"]):
                    candidates.append(dict(source=filename, **record))
        (selected / f"{node}_curve.json").write_text(json.dumps(candidates, indent=2))
        viable = [c for c in candidates if c["fpr"] <= MAX_FPR]
        if not viable:
            raise RuntimeError("No validation candidate under the FPR limit for " + node)
        choice = max(viable, key=quality)
        model, _ = load_checkpoint(base / choice["source"], cfg)
        # Bake the adjustment into the saved head, so ordinary argmax works unchanged.
        with torch.no_grad():
            model.net[-1].bias[0].add_(choice["offset"])
        metrics = evaluate_arrays(model, X, y, cfg["device"])
        if metrics["fpr"] > MAX_FPR:
            raise ValueError("saved model exceeds validation FPR constraint")
        decisions[node] = dict(choice=choice, validation=metrics)
        save_checkpoint(selected / f"{node}.pt", get_parameters(model), cfg,
                        dict(node=node, source=choice["source"], applied_benign_offset=choice["offset"]))
        print(node, choice, flush=True)
        del X, y
    (selected / "decisions.json").write_text(json.dumps(dict(max_validation_fpr=MAX_FPR, nodes=decisions), indent=2))


if __name__ == "__main__":
    select(load_config(CONFIG))
