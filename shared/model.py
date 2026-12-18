"""The ONE canonical model definition, plus weight utilities used by clients, server and experiments.

The layer layout matches campus_node/bank_node/iot_node (state-dict keys net.0, net.3, net.6, net.9).
No BatchNorm on purpose, so the state dict holds only learnable weights and averaging is simple.
"""
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn

from .schema import N_CLASSES, N_FEATURES, UNIFIED_CLASSES


class MLP(nn.Module):
    def __init__(self, in_dim, n_classes, hidden=(256, 128, 64), dropout=0.2):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def build_model(cfg):
    m = cfg["model"]
    return MLP(N_FEATURES, N_CLASSES, tuple(m["hidden"]), m["dropout"])


def initial_model(cfg):
    """Documented initialization: a fresh model built after seeding with cfg['seed']."""
    torch.manual_seed(int(cfg["seed"]))
    return build_model(cfg)


def get_parameters(model):
    """Model weights as a list of numpy arrays, in state-dict order."""
    return [v.detach().cpu().numpy().copy() for v in model.state_dict().values()]


def set_parameters(model, arrays):
    keys = list(model.state_dict().keys())
    if len(arrays) != len(keys):
        raise ValueError(f"expected {len(keys)} parameter arrays, got {len(arrays)}")
    new = OrderedDict()
    ref = model.state_dict()
    for k, a in zip(keys, arrays):
        a = np.asarray(a)
        if tuple(a.shape) != tuple(ref[k].shape):
            raise ValueError(f"shape mismatch for {k}: expected {tuple(ref[k].shape)}, got {tuple(a.shape)}")
        new[k] = torch.as_tensor(a, dtype=ref[k].dtype).clone()
    model.load_state_dict(new, strict=True)


def state_signature(model_or_state):
    sd = model_or_state.state_dict() if hasattr(model_or_state, "state_dict") else model_or_state
    return [(k, tuple(v.shape), str(v.dtype)) for k, v in sd.items()]


def save_checkpoint(path, arrays, cfg, extra=None):
    """Save parameter arrays in the same checkpoint format the nodes use (loadable with weights_only=True)."""
    model = build_model(cfg)
    set_parameters(model, arrays)
    ckpt = {
        "state_dict": model.state_dict(),
        "in_dim": N_FEATURES,
        "n_classes": N_CLASSES,
        "hidden": list(cfg["model"]["hidden"]),
        "dropout": float(cfg["model"]["dropout"]),
        "classes": list(UNIFIED_CLASSES),
        "task": "multiclass",
    }
    if extra:
        ckpt.update(extra)          # keep values simple (numbers / strings) so weights_only loading works
    torch.save(ckpt, path)


def load_checkpoint(path, cfg):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model, ckpt
