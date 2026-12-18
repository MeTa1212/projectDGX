"""Fit a local boosted classifier from traffic features and frozen FedAvg logits."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.refine_data import CONFIG, local_dir
from shared.config import NODES, load_config, shared_dir


def balance(labels, counts):
    # Soften duplicate frequency and class imbalance without discarding rare pairs.
    mass = np.minimum(counts, 64).astype(float) ** .25
    by_class = np.bincount(labels, weights=mass)
    w = mass / by_class[labels] ** .60
    return (w / w.mean()).astype("float32")


def train(cfg, name):
    start = time.time()
    d = local_dir(cfg, name)
    out = shared_dir(cfg) / "refinement"
    X = np.load(d/"train.npy", mmap_mode="r")
    with np.load(d/"meta.npz") as meta:
        classes, labels = np.unique(meta["y"],return_inverse=True)
        weights = balance(labels,meta["counts"])
    params = dict(objective="multi:softprob",num_class=len(classes),device="cuda:0",
                  tree_method="hist",max_bin=128,max_depth=8,min_child_weight=3,
                  subsample=.85,colsample_bytree=.85,eta=.14,reg_lambda=2.,
                  seed=cfg["seed"],nthread=4,eval_metric="mlogloss")
    print(name, "training", X.shape, classes,flush=True)
    dm = xgb.QuantileDMatrix(X,label=labels,weight=weights,max_bin=128,nthread=4)
    def progress():
        class Log(xgb.callback.TrainingCallback):
            def after_iteration(self, model, epoch, evals_log):
                if epoch % 20 == 0:
                    print(name,epoch+1,round(time.time()-start,1),"s",flush=True)
                return False
        return Log()
    model = xgb.train(params, dm, num_boost_round=120, callbacks=[progress()])
    device = json.loads(model.save_config())["learner"]["generic_param"]["device"]
    if not device.startswith("cuda"):
        raise RuntimeError(device)
    model.set_attr(classes=json.dumps(classes.tolist()),node=name)
    model.save_model(out / (name+".ubj"))
    info = dict(node=name,device=device,seconds=time.time()-start,params=params,
                classes=classes.tolist(),pairs=len(labels),rounds=model.num_boosted_rounds())
    (out/(name+"_fit.json")).write_text(json.dumps(info,indent=2))
    print(name,device,"complete", round(info["seconds"],2),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--nodes",nargs="+",choices=NODES,default=["bank","iot","campus"])
    cfg = load_config(CONFIG)
    for node in p.parse_args().nodes:
        train(cfg,node)
        gc.collect()
