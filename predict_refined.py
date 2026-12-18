"""Classify NetFlow CSVs using a frozen FedAvg model and one site's trained local tree model."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.refiner import CONFIG, Refiner, NODES, load_config, shared_dir
from shared.schema import FEATURES, UNIFIED_CLASSES


def transform(frame, scaler):
    if scaler["features"] != FEATURES:
        raise ValueError("Scaler schema mismatch")
    frame.columns = [str(c).strip().upper() for c in frame.columns]
    if frame.columns.has_duplicates:
        raise ValueError("Ambiguous column names")
    missing = set(FEATURES)-set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)}")
    raw = frame[FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64,copy=True)
    raw[~np.isfinite(raw)] = 0
    logged = (np.sign(raw)*np.log1p(np.abs(raw))).astype("f4")
    return np.ascontiguousarray((logged-np.asarray(scaler["mean"]))/np.asarray(scaler["scale"]),dtype="f4")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("node",choices=NODES)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--config",default=CONFIG)
    a=p.parse_args()
    cfg=load_config(a.config)
    base=shared_dir(cfg)
    ref=Refiner(cfg,a.node)
    policy=json.loads((base/"refinement"/(a.node+"_policy.json")).read_text())
    ref.validate_policy(policy)
    scaler=json.loads((base/"global_scaler.json").read_text())
    total=0
    with pd.read_csv(a.input,chunksize=32768,low_memory=False) as chunks:
        with a.output.open("x",encoding="utf-8",newline="") as out:
            writer=csv.writer(out)
            writer.writerow(["record","class_index","prediction","attack_alert"])
            for frame in chunks:
                pred=ref.predict(transform(frame,scaler),policy)
                writer.writerows((total+i,int(k),UNIFIED_CLASSES[k],int(k!=0)) for i,k in enumerate(pred,1))
                total+=len(pred)
    print(total,"flows classified",a.output)


if __name__ == "__main__":
    main()
