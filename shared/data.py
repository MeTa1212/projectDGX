"""Loading a node's arrays (local-scale or global-scale) with basic validation."""
import numpy as np

from .config import node_dirs
from .schema import N_CLASSES, N_FEATURES


def load_xy(path):
    d = np.load(path)
    X = np.ascontiguousarray(d["X"], dtype=np.float32)
    y = np.ascontiguousarray(d["y"], dtype=np.int64)
    if X.ndim != 2 or X.shape[1] != N_FEATURES:
        raise ValueError(f"{path}: expected X with {N_FEATURES} columns, got shape {X.shape}")
    if len(X) != len(y):
        raise ValueError(f"{path}: X has {len(X)} rows but y has {len(y)}")
    if y.min() < 0 or y.max() >= N_CLASSES:
        raise ValueError(f"{path}: class ids must be in 0..{N_CLASSES - 1}")
    if not np.isfinite(X).all():
        raise ValueError(f"{path}: X contains NaN or infinite values")
    return X, y


def load_split(cfg, node, split, scale="global"):
    """split: train | val | test.  scale: 'global' (shared scaling, used for FL) or 'local'."""
    key = "global_dir" if scale == "global" else "processed_dir"
    folder = node_dirs(cfg, node)[key]
    if cfg.get("storage") == "mapped":
        if scale != "global" or split not in ("train", "val", "test"):
            raise ValueError("invalid mapped split")
        X = np.memmap(folder / (split + ".f32"), dtype="<f4", mode="c").reshape(-1, N_FEATURES)
        y = np.memmap(folder / (split + ".labels"), dtype=np.uint8, mode="c")
        if len(X) != len(y) or y.max() >= N_CLASSES:
            raise ValueError("invalid mapped data")
        return X, y
    return load_xy(folder / f"{split}.npz")
