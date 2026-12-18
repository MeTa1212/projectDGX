"""Framework-independent client logic (roadmap Phase 2): get/set parameters, fit_local, evaluate_local.

A node's raw data and arrays never leave this object. Only parameter arrays, the number of training
examples and approved summary metrics are returned. The Flower wrapper (client_common.py) and the
in-process runner (experiments/run_fedavg_inprocess.py) both use this same class, so they behave identically.
"""
import time

import torch

from shared.config import NODES
from shared.data import load_split
from shared.metrics import evaluate_arrays
from shared.model import build_model, get_parameters, set_parameters
from shared.training import class_weights, fit_local


class NodeRuntime:
    def __init__(self, cfg, node, device=None, scale="global"):
        self.cfg, self.node = cfg, node
        self.index = NODES.index(node)
        self.seed = int(cfg["seed"])
        self.device = torch.device(device or cfg.get('device') or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.X_train, self.y_train = load_split(cfg, node, "train", scale)
        self.X_val, self.y_val = load_split(cfg, node, "val", scale)
        self.scale = scale
        self.class_w = class_weights(self.y_train)          # local only; not shared
        self.model = build_model(cfg)

    # --- parameter exchange -------------------------------------------------
    def get_parameters(self):
        return get_parameters(self.model)

    def set_parameters(self, arrays):
        set_parameters(self.model, arrays)

    # --- local training -----------------------------------------------------
    def fit_local(self, parameters, round_cfg):
        """Load global weights, train locally on this node's own training data, return new weights."""
        self.set_parameters(parameters)
        server_round = int(round_cfg["server_round"])
        seed = self.seed + server_round * 1000 + self.index
        t0 = time.time()
        loss = fit_local(
            self.model, self.X_train, self.y_train,
            epochs=int(round_cfg["local_epochs"]), batch_size=int(round_cfg["batch_size"]),
            lr=float(round_cfg["lr"]), weight_decay=float(round_cfg["weight_decay"]),
            class_w=self.class_w, seed=seed, device=self.device, mu=float(round_cfg.get("mu", 0.0)))
        n = len(self.y_train)          # examples used for training in this round (each epoch uses all of them)
        metrics = {"node": self.node, "device": str(next(self.model.parameters()).device),
                   "round": server_round, "train_loss": float(loss),
                   "train_seconds": time.time() - t0, "n_train": n}
        return self.get_parameters(), n, metrics

    # --- evaluation ---------------------------------------------------------
    def evaluate_local(self, parameters, split="val"):
        """Evaluate the given weights on this node's own validation or test data."""
        self.set_parameters(parameters)
        if split == "test":
            X, y = load_split(self.cfg, self.node, split, self.scale)
        else:
            X, y = {"train": (self.X_train, self.y_train), "val": (self.X_val, self.y_val)}[split]
        m = evaluate_arrays(self.model, X, y, self.device)
        return m["loss"], len(y), m


def flat_metrics(node, split, m):
    """Flatten metrics into the plain {name: number or string} form Flower can transport."""
    out = {"node": node, "split": split}
    for k in ("accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall", "fpr",
              "attack_detection_rate"):
        if m.get(k) is not None:
            out[k] = float(m[k])
    for cls, r in m["per_class_recall"].items():
        out[f"recall_{cls}"] = float(r)
    return out
