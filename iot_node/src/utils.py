"""Shared helpers: config, seeding, unified label space, metrics.

The UNIFIED_CLASSES list is the label space shared by ALL future nodes
(campus, bank, IoT). Keep the order fixed so every node's output layer matches.
"""
import argparse
import random
from pathlib import Path

import numpy as np
import yaml

UNIFIED_CLASSES = [
    "Benign",          # 0
    "DoS_DDoS",        # 1
    "Recon",           # 2
    "BruteForce",      # 3
    "Web",             # 4
    "Botnet",          # 5
    "Infiltration",    # 6
    "Exploit",         # 7
    "Backdoor",        # 8
    "MITM_Ransomware", # 9
]
CLASS_INDEX = {c: i for i, c in enumerate(UNIFIED_CLASSES)}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    return p.parse_args()


def load_config(path="config.yaml"):
    with open(path, encoding="utf-8-sig") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def map_label(raw):
    """Map a raw dataset label to a unified class name, or None if unknown.

    Keyword based so it tolerates variants such as 'DDoS attacks-LOIC-HTTP',
    'Brute Force -Web', 'Bot', 'Web Attacks'. Run inspect_data.py to confirm
    nothing important ends up unmapped.
    """
    s = str(raw).strip().lower()
    if s in ("benign", "normal"):
        return "Benign"
    if any(k in s for k in ("xss", "sql", "web", "inject")):
        return "Web"
    if any(k in s for k in ("brute", "patator", "password", "ftp", "ssh")):
        return "BruteForce"
    if "infil" in s:
        return "Infiltration"
    if "bot" in s:
        return "Botnet"
    if "scan" in s or "recon" in s:
        return "Recon"
    if "dos" in s:  # also matches ddos
        return "DoS_DDoS"
    if "backdoor" in s:
        return "Backdoor"
    if any(k in s for k in ("exploit", "shellcode", "worm", "fuzz", "generic", "analysis")):
        return "Exploit"
    if any(k in s for k in ("mitm", "ransom")):
        return "MITM_Ransomware"
    return None


def get_classes(task):
    return ["Benign", "Attack"] if task == "binary" else UNIFIED_CLASSES


def make_targets(y, task):
    return (y > 0).astype(np.int64) if task == "binary" else y.astype(np.int64)


def compute_metrics(y_true, y_pred, classes):
    """Macro F1 over classes present in y_true, per-class recall, FPR, detection rate."""
    from sklearn.metrics import f1_score, recall_score

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    present = sorted(int(c) for c in np.unique(y_true))
    macro_f1 = f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    benign = y_true == 0
    attack = ~benign
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(macro_f1),
        "per_class_recall": {classes[c]: float(r) for c, r in zip(present, rec)},
        "false_positive_rate": float((y_pred[benign] != 0).mean()) if benign.any() else None,
        "attack_detection_rate": float((y_pred[attack] != 0).mean()) if attack.any() else None,
    }


def holdout_detection_rate(y_pred_holdout):
    """Share of never-seen attack flows predicted as anything other than Benign."""
    return float((np.asarray(y_pred_holdout) != 0).mean())


def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)
    return Path(p)

