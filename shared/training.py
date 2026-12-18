"""Local training used by every client (and by the standalone baselines)."""
import numpy as np
import torch
import torch.nn as nn

from .schema import N_CLASSES


def class_weights(y, n_classes=N_CLASSES):
    """Square-root inverse-frequency weights over classes present locally; absent classes get 0.

    Computed locally from the node's own labels. Nothing about them is sent to the server.
    """
    counts = np.bincount(y, minlength=n_classes).astype(float)
    present = counts > 0
    w = np.zeros(n_classes)
    w[present] = (counts[present].sum() / (present.sum() * counts[present])) ** 0.5
    w[present] /= w[present].mean()
    return w.astype("float32")


def fit_local(model, X, y, *, epochs, batch_size, lr, weight_decay, class_w, seed, device, mu=0.0):
    """Train `model` in place for `epochs` passes over (X, y). Returns the mean training loss.

    A fresh AdamW optimizer is created on every call (optimizer state is not shared in FedAvg).
    Seeding makes shuffling and dropout reproducible for a given (seed, data, weights).
    """
    torch.manual_seed(int(seed))
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    model.to(device)
    if not np.isfinite(mu) or mu < 0:
        raise ValueError("invalid proximal coefficient")
    anchor = [p.detach().clone() for p in model.parameters()] if mu else []
    model.train()
    mapped = isinstance(X, np.memmap)
    # Keep each client's GPU input allocation bounded, even for multi-GB datasets.
    block_size = batch_size * 8 if mapped else len(X)
    if not mapped:
        X_all = torch.from_numpy(X).to(device)
        y_all = torch.from_numpy(y).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_w, device=device))
    total = torch.zeros((), device=device)
    seen = 0
    for epoch in range(int(epochs)):
        starts = range(0, len(X), block_size)
        order = torch.randperm(len(starts), generator=gen).tolist() if mapped else [0]
        for block in order:
            start = starts[block]
            if mapped:
                Xt = torch.from_numpy(X[start:start+block_size]).to(device)
                yt = torch.from_numpy(y[start:start+block_size]).to(device, dtype=torch.long)
            else:
                Xt, yt = X_all, y_all
            perm = torch.randperm(len(Xt), generator=gen).to(device)
            for i in range(0, len(Xt), batch_size):
                idx = perm[i:i + batch_size]
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(Xt[idx]), yt[idx])
                if mu:
                    loss = loss + (mu / 2) * sum((p - a).square().sum()
                                                 for p, a in zip(model.parameters(), anchor))
                loss.backward()
                opt.step()
                total += loss.detach() * len(idx)
                seen += len(idx)
        if mapped:
            print(f"Epoch {epoch+1}/{epochs} completed, {len(X):,} examples", flush=True)
    if seen != len(X) * int(epochs) or not torch.isfinite(total):
        raise RuntimeError("incomplete training pass or non-finite loss")
    return total.item() / max(seen, 1)
