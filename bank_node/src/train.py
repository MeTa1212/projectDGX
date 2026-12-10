"""Train the campus MLP.

    python src/train.py --config config.yaml

Functions train_local() and predict() are written so a federated client can call them later.
"""
import json
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from model import build_model, get_weights, set_weights
from utils import ensure_dir, get_classes, load_config, make_targets, parse_args, set_seed


def class_weights(y, n_classes):
    """Square-root inverse frequency over classes that actually occur (absent classes get 0)."""
    counts = np.bincount(y, minlength=n_classes).astype(float)
    present = counts > 0
    w = np.zeros(n_classes)
    w[present] = (counts[present].sum() / (present.sum() * counts[present])) ** 0.5
    w[present] /= w[present].mean()
    return w.astype("float32")


@torch.no_grad()
def predict(model, X, device, bs=65536):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(model(X[i:i + bs].to(device)).argmax(1).cpu())
    return torch.cat(out).numpy()


def train_local(model, X_tr, y_tr, X_val, y_val, device, epochs, batch_size, lr, weight_decay,
                patience, n_classes, class_w=None, verbose=True):
    """Train for up to `epochs`; keep the weights with the best validation macro F1."""
    model.to(device)
    X_tr, y_tr = X_tr.to(device), y_tr.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss(weight=None if class_w is None else torch.tensor(class_w, device=device))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    yv = y_val.numpy()
    present = sorted(int(c) for c in np.unique(yv))

    best_f1, best_state, bad, history = -1.0, None, 0, []
    n = len(X_tr)
    for ep in range(1, epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = loss_fn(model(X_tr[idx]), y_tr[idx])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(idx)
        f1 = f1_score(yv, predict(model, X_val, device), labels=present, average="macro", zero_division=0)
        history.append({"epoch": ep, "train_loss": total / n, "val_macro_f1": float(f1)})
        if verbose:
            print(f"epoch {ep:3d}  loss {total / n:.4f}  val macro-F1 {f1:.4f}  ({time.time() - t0:.1f}s)", flush=True)
        if f1 > best_f1:
            best_f1, bad = f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print("early stopping")
                break
    model.load_state_dict(best_state)
    return history, best_f1


def main():
    cfg = load_config(parse_args().config)
    set_seed(cfg["seed"])
    t, task = cfg["train"], cfg["train"]["task"]
    classes = get_classes(task)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    proc = cfg["paths"]["processed_dir"]
    tr, va = np.load(f"{proc}/train.npz"), np.load(f"{proc}/val.npz")
    y_tr, y_va = make_targets(tr["y"], task), make_targets(va["y"], task)
    X_tr, X_va = torch.from_numpy(tr["X"]), torch.from_numpy(va["X"])

    model = build_model(cfg, in_dim=X_tr.shape[1], n_classes=len(classes))
    history, best_f1 = train_local(
        model, X_tr, torch.from_numpy(y_tr), X_va, torch.from_numpy(y_va), device,
        epochs=t["epochs"], batch_size=t["batch_size"], lr=t["lr"], weight_decay=t["weight_decay"],
        patience=t["patience"], n_classes=len(classes), class_w=class_weights(y_tr, len(classes)))

    art = ensure_dir(cfg["paths"]["artifacts_dir"])
    torch.save({"state_dict": model.state_dict(), "in_dim": X_tr.shape[1], "n_classes": len(classes),
                "hidden": cfg["model"]["hidden"], "dropout": cfg["model"]["dropout"],
                "classes": classes, "task": task}, art / "model.pt")
    (art / "train_history.json").write_text(json.dumps(history, indent=2))
    print(f"saved {art / 'model.pt'}  (best val macro-F1 {best_f1:.4f})")


if __name__ == "__main__":
    main()
