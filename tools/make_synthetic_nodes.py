"""Create FAKE data for the three nodes so the whole federated pipeline can be tested without the DGX.

    python tools/make_synthetic_nodes.py [--root .] [--break iot:features]

For each node it writes what the node's own pipeline would have produced:
    <node>_node/data/processed/{train,val,test}.npz   (locally scaled, like preprocess.py)
    <node>_node/artifacts/{scaler.joblib, feature_names.json, model.pt}
Each node sees different attack classes and has its own traffic "environment", so the data is non-IID.
Numbers are random; results on this data only prove the code works, nothing about real traffic.

--break node:kind   deliberately makes one node incompatible, to test the compatibility gate.
                    kind = features | classes | shape
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import json
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from shared.model import MLP
from shared.schema import CLASS_INDEX, FEATURES, N_CLASSES, N_FEATURES, UNIFIED_CLASSES

PLAN = {   # which classes each node sees, and how many flows it has
    "bank":   {"n": 20000, "p": {"Benign": .70, "DoS_DDoS": .06, "Recon": .10, "Exploit": .10, "Backdoor": .04}},
    "campus": {"n": 30000, "p": {"Benign": .60, "DoS_DDoS": .10, "BruteForce": .08, "Web": .08,
                                 "Botnet": .08, "Infiltration": .06}},
    "iot":    {"n": 24000, "p": {"Benign": .40, "DoS_DDoS": .12, "Recon": .12, "BruteForce": .08, "Web": .10,
                                 "Backdoor": .08, "MITM_Ransomware": .10}},
}


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def make_node(node, centers, rng):
    plan = PLAN[node]
    names = list(plan["p"])
    probs = np.array([plan["p"][c] for c in names]); probs = probs / probs.sum()
    labels = rng.choice(len(names), size=plan["n"], p=probs)
    y = np.array([CLASS_INDEX[names[i]] for i in labels], dtype=np.int64)
    shift = rng.normal(0, 0.35, N_FEATURES)                       # this node's traffic environment
    raw = np.exp(2.0 + centers[y] + shift + rng.normal(0, 1.0, (len(y), N_FEATURES)))
    return signed_log(raw), y


def save_node(root, node, X, y, seed, brk):
    base = root / f"{node}_node"
    (base / "data" / "processed").mkdir(parents=True, exist_ok=True)
    (base / "artifacts").mkdir(parents=True, exist_ok=True)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)
    scaler = StandardScaler().fit(X_tr)                            # per-node scaler, like the real pipeline
    for name, a, b in (("train", X_tr, y_tr), ("val", X_va, y_va), ("test", X_te, y_te)):
        np.savez(base / "data" / "processed" / f"{name}.npz", X=scaler.transform(a).astype("float32"), y=b)
    joblib.dump(scaler, base / "artifacts" / "scaler.joblib")

    feats, classes, hidden = list(FEATURES), list(UNIFIED_CLASSES), (256, 128, 64)
    if brk == "features":
        feats[3], feats[4] = feats[4], feats[3]                    # same names, different ORDER
    elif brk == "classes":
        classes[1], classes[2] = classes[2], classes[1]            # class indices mean different things
    elif brk == "shape":
        hidden = (128, 64)                                         # different architecture
    (base / "artifacts" / "feature_names.json").write_text(json.dumps(feats, indent=2))
    torch.manual_seed(seed)
    model = MLP(N_FEATURES, N_CLASSES, hidden, 0.2)               # stands in for the node's trained model
    torch.save({"state_dict": model.state_dict(), "in_dim": N_FEATURES, "n_classes": N_CLASSES,
                "hidden": list(hidden), "dropout": 0.2, "classes": classes, "task": "multiclass"},
               base / "artifacts" / "model.pt")
    present = {UNIFIED_CLASSES[c]: int(n) for c, n in enumerate(np.bincount(y_tr, minlength=N_CLASSES)) if n}
    print(f"{node:7s} train={len(y_tr):6d} val={len(y_va):5d} test={len(y_te):5d}  classes={present}"
          + (f"   [deliberately broken: {brk}]" if brk else ""))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--break", dest="brk", default=None, help="e.g. iot:features, bank:classes, campus:shape")
    a = p.parse_args()
    root = Path(a.root)
    broken = dict([a.brk.split(":")]) if a.brk else {}
    rng = np.random.default_rng(1234)
    centers = rng.normal(0, 0.55, (N_CLASSES, N_FEATURES))        # the same class looks similar at every node
    for i, node in enumerate(PLAN):
        X, y = make_node(node, centers, np.random.default_rng(100 + i))
        save_node(root, node, X, y, seed=7 + i, brk=broken.get(node))


if __name__ == "__main__":
    main()
