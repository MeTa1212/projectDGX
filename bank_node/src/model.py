"""MLP model plus helpers that will be reused by every federated client.

No BatchNorm on purpose: running statistics complicate weight averaging in FL.
"""
import numpy as np
import torch
import torch.nn as nn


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


def get_weights(model):
    """Weights as a list of numpy arrays (what a federated client sends to the server)."""
    return [v.detach().cpu().numpy() for v in model.state_dict().values()]


def set_weights(model, weights):
    """Load a list of numpy arrays (what a federated client receives from the server)."""
    keys = model.state_dict().keys()
    model.load_state_dict({k: torch.tensor(w) for k, w in zip(keys, weights)})


def build_model(ckpt_or_cfg, in_dim=None, n_classes=None):
    if isinstance(ckpt_or_cfg, dict) and "state_dict" in ckpt_or_cfg:
        c = ckpt_or_cfg
        m = MLP(c["in_dim"], c["n_classes"], tuple(c["hidden"]), c["dropout"])
        m.load_state_dict(c["state_dict"])
        return m
    return MLP(in_dim, n_classes, tuple(ckpt_or_cfg["model"]["hidden"]), ckpt_or_cfg["model"]["dropout"])
