"""Build node-local training caches from every mapped row. Retain multiplicity."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import load_config, shared_dir, node_dirs
from shared.data import load_split
from shared.model import load_checkpoint
from shared.schema import N_FEATURES, N_CLASSES
from tools.prepare_full import keys

CONFIG = "federated_artifacts/full/config.yaml"
BLOCK = 65536


def local_dir(cfg, node):
    return node_dirs(cfg, node)["global_dir"] / "refinement"


def collapse(X, y):
    # Group only exact feature-label pairs. Multiple labels on one vector stay separate.
    code = np.empty(len(y), dtype=np.uint64)
    for start in range(0, len(y), BLOCK):
        sl = slice(start, start+BLOCK)
        code[sl] = keys(np.asarray(X[sl])) ^ (y[sl].astype(np.uint64)*np.uint64(0x9E3779B97F4A7C15))
    order = np.argsort(code, kind="stable")
    ordered = code[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    indices = order[starts]
    counts = np.diff(np.r_[starts, len(order)])
    # Check for collisions with a strict equality check, in original row order.
    representatives = np.empty(len(y), dtype=np.int32)
    representatives[order] = np.repeat(indices,counts)
    for start in range(0, len(y), BLOCK):
        sl = slice(start,start+BLOCK)
        ids = representatives[sl]
        if not np.array_equal(y[sl],y[ids]) or not np.array_equal(X[sl],X[ids]):
            raise ValueError("hash collision")
    ids = np.argsort(indices)
    return indices[ids],counts[ids]


@torch.no_grad()
def augment(model, X):
    x = np.ascontiguousarray(X, dtype=np.float32)
    scores = model(torch.from_numpy(x).to("cuda")).cpu().numpy()
    return np.column_stack((x, scores))


def build(cfg, node, model):
    d = local_dir(cfg,node)
    d.mkdir(exist_ok=True)
    X, y = load_split(cfg,node,"train")
    first, counts = collapse(X,y)
    labels = y[first]
    expected = np.bincount(y,minlength=N_CLASSES)
    assert np.array_equal(expected, np.bincount(labels,weights=counts,minlength=N_CLASSES))
    result = dict(rows=len(y), pairs=len(first), max_repeats=int(counts.max()),
                  original=expected.tolist(), distinct=np.bincount(labels,minlength=N_CLASSES).tolist())
    print(node,result,flush=True)
    features = np.lib.format.open_memmap(d/"train.npy", mode="w+", dtype="f4",
                                        shape=(len(labels),N_FEATURES+N_CLASSES))
    for start in range(0,len(first),BLOCK):
        sl = slice(start,start+BLOCK)
        features[sl] = augment(model, X[first[sl]])
    features.flush()
    np.savez(d/"meta.npz", y=labels.astype("u1"), counts=counts.astype("i4"))
    out = shared_dir(cfg)/"refinement"
    out.mkdir(exist_ok=True)
    (out/f"{node}_counts.json").write_text(json.dumps(result,indent=2))
    print(node, "cache ready",flush=True)


if __name__ == "__main__":
    cfg=load_config(CONFIG)
    model=load_checkpoint(shared_dir(cfg)/"checkpoints/global_latest.pt",cfg)[0].eval().cuda()
    for name in ("bank","iot","campus"):
        build(cfg,name,model)
