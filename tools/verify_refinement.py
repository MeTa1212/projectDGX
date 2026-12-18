"""Verify the packaged inference path against all original held-out rows."""
from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.refiner import CONFIG, Refiner, load_config, shared_dir, NODES, load_split, digest
from experiments.calibrate_refiners import MAX_FPR, MAX_PAIR_FPR, report


def read(p):
    return json.loads(p.read_text())


def main():
    cfg=load_config(CONFIG)
    root=shared_dir(cfg)
    base=root/"refinement"
    splits=read(root/"data_report.json")
    scores=read(base/"test.json")
    hashes=read(base/"policy_hashes.json")
    result={}
    for n in NODES:
        model=Refiner(cfg,n)
        policy_file=base/(n+"_policy.json")
        policy=read(policy_file)
        assert hashes[n]==digest(policy_file)
        model.validate_policy(policy)
        fit=read(base/(n+"_fit.json"))
        assert fit["device"].startswith("cuda")
        counts=read(base/(n+"_counts.json"))
        assert counts["rows"]==splits[n]["splits"]["train"]["rows"]
        assert counts["pairs"]==fit["pairs"]
        val=read(base/(n+"_validation.json"))["adjusted"]
        assert val["flow"]["fpr"]<=MAX_FPR and val["pair"]["fpr"]<=MAX_PAIR_FPR
        X,y=load_split(cfg,n,"test")
        pred=np.empty(len(y),dtype=np.uint8)
        for i in range(0,len(y),32768):
            sl=slice(i,i+32768)
            pred[sl]=model.predict(np.asarray(X[sl]),policy)
        m=report(y,pred,None)
        assert m["confusion"]==scores[n]["refined"]["flow"]["confusion"]
        assert m["n"]==splits[n]["splits"]["test"]["rows"]
        result[n]=dict(rows=m["n"],checkpoint_hashes=policy["identity"],policy_sha256=hashes[n])
        print(n,len(y),"verified",flush=True)
        del X,y,pred,model
    (base/"verified.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
