"""Node-local inference, preserving the canonical class indices."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.refine_data import CONFIG, augment, BLOCK, collapse
from shared.config import NODES, load_config, shared_dir
from shared.data import load_split
from shared.model import load_checkpoint
from shared.schema import N_CLASSES, N_FEATURES


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Refiner:
    def __init__(self,cfg,node):
        self.root = shared_dir(cfg)
        self.folder = self.root/"refinement"
        self.node = node
        self.global_path = self.root/"checkpoints/global_latest.pt"
        self.tree_path = self.folder/(node+".ubj")
        self.model = load_checkpoint(self.global_path,cfg)[0].eval().cuda()
        self.tree = xgb.Booster()
        self.tree.load_model(self.tree_path)
        self.tree.set_param({"device":"cuda:0","nthread":4})
        if self.tree.attr("node") != node:
            raise ValueError("wrong site")
        self.classes = np.array(json.loads(self.tree.attr("classes")))
        self.identity = dict(node=node,global_sha256=digest(self.global_path),tree_sha256=digest(self.tree_path),
                             scaler_sha256=digest(self.root/"global_scaler.json"))

    def logits(self,X):
        if X.ndim != 2 or X.shape[1] != N_FEATURES or not np.isfinite(X).all():
            raise ValueError("expected finite, globally scaled features")
        Z = augment(self.model,X)
        d = xgb.DMatrix(Z,nthread=4)
        raw = self.tree.predict(d,output_margin=True)
        if not np.isfinite(raw).all():
            raise ValueError("nonfinite predictions")
        return raw, Z[:,N_FEATURES:]

    def validate_policy(self,policy):
        if policy["identity"] != self.identity or policy["classes"] != self.classes.tolist():
            raise ValueError("model, scaler or node mismatch")

    def predict(self,X,policy):
        self.validate_policy(policy)
        logits, shared = self.logits(X)
        return decide(logits, shared, self.classes, policy)


def require_confirmation(logits,shared,classes,guarded):
    # For the dominant source of benign false alerts, require agreement
    # on the binary alarm from the frozen global model before issuing it.
    if not guarded:
        return np.zeros(len(logits),dtype=bool)
    raw = classes[logits.argmax(1)]
    return np.isin(raw,guarded) & (shared.argmax(1)==0)


def decide(logits,shared,classes,policy):
    scores = logits + np.asarray(policy["offsets"],dtype=np.float32)
    if "benign_if_confirmed" in policy:
        agree = shared.argmax(1)!=0
        scores[agree,0] = logits[agree,0] + policy["benign_if_confirmed"]
    result = classes[scores.argmax(1)]
    result[require_confirmation(logits,shared,classes,policy["guarded"])] = 0
    return result


def collect(cfg,refiner,split):
    X,y = load_split(cfg,refiner.node,split)
    ids,counts = collapse(np.asarray(X),np.asarray(y))
    K = len(refiner.classes)
    local = np.empty((len(ids),K),dtype=np.float32)
    shared = np.empty((len(ids),N_CLASSES),dtype=np.float32)
    for start in range(0,len(ids),BLOCK):
        sl = slice(start,start+BLOCK)
        local[sl], shared[sl] = refiner.logits(X[ids[sl]])
    return local,shared,np.asarray(y[ids],dtype=np.int64),counts


if __name__ == "__main__":
    cfg=load_config(CONFIG)
    from experiments.refine_data import local_dir
    for n in ("bank","iot","campus"):
        rt=Refiner(cfg,n)
        scores,shared,y,counts=collect(cfg,rt,"val")
        np.savez(local_dir(cfg,n)/"validation.npz", scores=scores,shared=shared,y=y,counts=counts,
                 classes=rt.classes,identity=json.dumps(rt.identity))
        print(n,len(y),counts.sum(),flush=True)
