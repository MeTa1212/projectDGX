"""IoT MLP model compatible with Campus and Bank federated clients."""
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
    """Export model parameters as NumPy arrays for federated aggregation."""
    return [v.detach().cpu().numpy().copy()
            for v in model.state_dict().values()]


def set_weights(model, weights):
    """Load parameters received from the federated server."""
    keys = model.state_dict().keys()
    model.load_state_dict({
        k: torch.as_tensor(w, dtype=model.state_dict()[k].dtype)
        for k, w in zip(keys, weights)
    })


def build_model(ckpt_or_cfg, in_dim=None, n_classes=None):
    """Build from config or restore a saved checkpoint."""
    if isinstance(ckpt_or_cfg, dict) and "state_dict" in ckpt_or_cfg:
        c = ckpt_or_cfg
        model = MLP(
            c["in_dim"], c["n_classes"],
            tuple(c["hidden"]), c["dropout"]
        )
        model.load_state_dict(c["state_dict"])
        return model

    return MLP(
        in_dim,
        n_classes,
        tuple(ckpt_or_cfg["model"]["hidden"]),
        ckpt_or_cfg["model"]["dropout"]
    )
