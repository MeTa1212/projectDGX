"""Evaluation with one fixed set of metric definitions, used everywhere.

Averages (macro) are taken over the classes that actually occur in y_true, so a node is not
penalised for classes it never sees. Per-class recall is reported for those classes only.
"""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (confusion_matrix, f1_score, precision_score, recall_score)

from .schema import UNIFIED_CLASSES


@torch.no_grad()
def predict_logits(model, X, device, batch_size=65536):
    model.eval()
    model.to(device)
    X = torch.as_tensor(X)
    return torch.cat([model(X[i:i + batch_size].to(device)).cpu() for i in range(0, len(X), batch_size)])


def metrics_from_predictions(y_true, y_pred, loss=None):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    present = sorted(int(c) for c in np.unique(y_true))
    rec = recall_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    benign, attack = y_true == 0, y_true != 0
    labels_cm = sorted(set(present) | set(int(c) for c in np.unique(y_pred)))
    out = {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "fpr": float((y_pred[benign] != 0).mean()) if benign.any() else None,
        "attack_detection_rate": float((y_pred[attack] != 0).mean()) if attack.any() else None,
        "per_class_recall": {UNIFIED_CLASSES[c]: float(r) for c, r in zip(present, rec)},
        "per_class_support": {UNIFIED_CLASSES[c]: int((y_true == c).sum()) for c in present},
        "confusion": {"labels": [UNIFIED_CLASSES[c] for c in labels_cm],
                      "matrix": confusion_matrix(y_true, y_pred, labels=labels_cm).tolist()},
    }
    if loss is not None:
        out["loss"] = float(loss)
    return out


def evaluate_arrays(model, X, y, device):
    if isinstance(X, np.memmap):
        return evaluate_mapped(model, X, y, device)
    logits = predict_logits(model, X, device)
    loss = F.cross_entropy(logits, torch.as_tensor(y), reduction="mean").item()
    return metrics_from_predictions(y, logits.argmax(1).numpy(), loss=loss)


def predict_classes(model, X, device):
    return predict_logits(model, X, device).argmax(1).numpy()


def from_confusion(matrix, loss=None):
    """Recover the same metrics as metrics_from_predictions using bounded memory."""
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    hits = matrix.diagonal()
    present = np.flatnonzero(support)
    labels = np.flatnonzero(support + predicted)
    precision = hits / np.maximum(predicted, 1)
    recall = hits / np.maximum(support, 1)
    f1 = 2 * hits / np.maximum(predicted + support, 1)
    n = int(support.sum())
    return {
        "n": n, **({"loss": float(loss)} if loss is not None else {}),
        "accuracy": float(hits.sum()/n),
        "macro_f1": float(f1[present].mean()), "weighted_f1": float(f1 @ support / n),
        "macro_precision": float(precision[present].mean()), "macro_recall": float(recall[present].mean()),
        "fpr": float((support[0]-hits[0])/support[0]) if support[0] else None,
        "attack_detection_rate": float(matrix[1:,1:].sum()/(n-support[0])) if n > support[0] else None,
        "per_class_recall": {UNIFIED_CLASSES[i]: float(recall[i]) for i in present},
        "per_class_support": {UNIFIED_CLASSES[i]: int(support[i]) for i in present},
        "confusion": {"labels": [UNIFIED_CLASSES[i] for i in labels],
                      "matrix": matrix[np.ix_(labels, labels)].tolist()},
    }


@torch.no_grad()
def evaluate_mapped(model, X, y, device, batch_size=32768):
    model.eval()
    model.to(device)
    k = len(UNIFIED_CLASSES)
    matrix = np.zeros((k, k), dtype=np.int64)
    loss = 0.
    for start in range(0, len(X), batch_size):
        end = start + batch_size
        target = torch.from_numpy(y[start:end]).to(device, dtype=torch.long)
        logits = model(torch.from_numpy(X[start:end]).to(device))
        loss += F.cross_entropy(logits, target, reduction="sum").item()
        codes = (k * target + logits.argmax(1)).cpu().numpy()
        matrix += np.bincount(codes, minlength=k*k).reshape(k, k)
    if not np.isfinite(loss) or matrix.sum() != len(y):
        raise ValueError("invalid predictions")
    return from_confusion(matrix, loss / len(y))
