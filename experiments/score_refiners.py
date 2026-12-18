"""Score frozen local policies on every held-out row, with duplicate-aware reporting."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.refiner import (CONFIG, NODES, Refiner, collect, decide, digest,
                                 load_config, shared_dir)
from experiments.calibrate_refiners import report
from shared.schema import UNIFIED_CLASSES


def evaluate():
    cfg = load_config(CONFIG)
    base = shared_dir(cfg)
    out = base/"refinement"
    paths = {n:out/(n+"_policy.json") for n in NODES}
    policy_hashes = {n:digest(p) for n,p in paths.items()}
    (out/"policy_hashes.json").write_text(json.dumps(policy_hashes,indent=2))
    policies = {n:json.loads(p.read_text()) for n,p in paths.items()}
    previous = json.loads((base/"optimization/test.json").read_text())
    result = {}
    for n in NODES:
        rt = Refiner(cfg,n)
        rt.validate_policy(policies[n])
        logits, shared, y, counts = collect(cfg,rt,"test")
        predictions = dict(fedavg=shared.argmax(1),uncalibrated=rt.classes[logits.argmax(1)],
                           refined=decide(logits,shared,rt.classes,policies[n]))
        metrics = {}
        dominant = np.argmax(counts*(y==0))
        for name,p in predictions.items():
            metrics[name] = dict(flow=report(y,p,counts),pair=report(y,p,None),
                                 top_benign_count=int(counts[dominant]),
                                 top_benign_label=UNIFIED_CLASSES[p[dominant]])
            m = metrics[name]["flow"]
            print(n,name,m["n"],*(round(m[k],6) for k in ("macro_f1","attack_detection_rate","fpr","accuracy")),flush=True)
        if metrics["fedavg"]["flow"]["confusion"] != previous[n]["fedavg"]["confusion"]:
            raise ValueError("FedAvg reference did not reproduce")
        if policy_hashes[n]!=digest(paths[n]):
            raise ValueError("policy changed during evaluation")
        result[n]=metrics
        del logits, shared, y, counts
    (out/"test.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__ == "__main__":
    evaluate()
