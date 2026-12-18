"""Tune multiclass decisions on validation data only, retaining both row and group metrics."""
import sys
from pathlib import Path
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.refiner import CONFIG, NODES, load_config, shared_dir, decide, require_confirmation
from experiments.refine_data import local_dir
from shared.metrics import from_confusion
from shared.schema import N_CLASSES

GRID = np.arange(-6, 6.01, .25, dtype=np.float32)
MAX_FPR = .01
MAX_PAIR_FPR = .03


def report(y,pred,w):
    cm = np.bincount(N_CLASSES*y.astype(np.int64)+pred,weights=w,minlength=N_CLASSES**2)
    m = from_confusion(cm.reshape(N_CLASSES,N_CLASSES).astype(np.int64),0.)
    del m["loss"]
    return m


def guard_classes(y,raw,w):
    alarms = np.bincount(raw[y==0],weights=w[y==0],minlength=N_CLASSES)
    return [c for c in range(1,N_CLASSES) if alarms[c] > MAX_FPR*alarms.sum()
            and alarms[c] > .5*alarms[1:].sum()]


def sweep(y,scores,classes,index,w,blocked,grid=GRID):
    """All offsets for one class in a single pass, exact argmax tie order."""
    best = scores.copy()
    best[:,index] = -np.inf
    other = best.argmax(1)
    gap = best[np.arange(len(y)),other] - scores[:,index]
    cutoff = np.searchsorted(grid,gap,side="right")
    ties = index < other
    cutoff[ties] = np.searchsorted(grid,gap[ties],side="left")
    pred = classes[other]
    pred[blocked] = 0
    cutoff[blocked] = len(grid)
    k = N_CLASSES
    code = (cutoff*k+y)*k+pred
    hist = np.bincount(code,weights=w,minlength=(len(grid)+1)*k*k).reshape(-1,k,k)
    changed = np.cumsum(hist[:-1],axis=0)
    cms = hist.sum(axis=0)-changed
    cms[:,:,classes[index]] += changed.sum(axis=2)
    return cms


def objective(cms):
    support=cms.sum(axis=2)
    guess=cms.sum(axis=1)
    correct=cms.diagonal(axis1=1,axis2=2)
    f1=2*correct/np.maximum(1,support+guess)
    macro=f1[:,support[0]>0].mean(axis=1)
    fpr=1-cms[:,0,0]/support[:,0]
    detection=1-cms[:,1:,0].sum(axis=1)/support[:,1:].sum(axis=1)
    return .75*macro+.25*detection,fpr


def agreement_thresholds(y,logits,shared,classes,counts,blocked,offsets):
    # When FedAvg also raises an alert, the local model may need less evidence.
    confirmed = shared.argmax(1)!=0
    scores = logits+offsets
    scores[:,0] = logits[:,0]
    def combos(weight):
        parts = []
        for mask in (confirmed,~confirmed):
            mass = weight[mask] if weight is not None else None
            parts.append(sweep(y[mask],scores[mask],classes,0,mass,blocked[mask]))
        return (parts[0][:,None]+parts[1][None,:]).reshape(-1,N_CLASSES,N_CLASSES)
    row,fp = objective(combos(counts))
    pair,pfp = objective(combos(None))
    yes,no = (a.ravel() for a in np.meshgrid(GRID, GRID, indexing="ij"))
    possible=(yes<=no)&(fp<=MAX_FPR)&(pfp<=MAX_PAIR_FPR)
    if not possible.any():
        raise ValueError("invalid threshold grid")
    score=.65*row+.35*pair-.0001*(yes**2+no**2)
    pick=np.argmax(np.where(possible,score,-np.inf))
    return float(yes[pick]),float(no[pick])


def calibrate(y,logits,shared,classes,counts):
    raw = classes[logits.argmax(1)]
    guarded = guard_classes(y,raw,counts)
    blocked = require_confirmation(logits,shared,classes,guarded)
    # Try the shared starting offset plus per-attack margins based on
    # class-specific upper tails among benign validation predictions.
    starts = [np.zeros(len(classes),dtype=np.float32)]
    if guarded:
        benign = (y==0) & ~blocked
        for q in (.995,.999):
            z = np.zeros(len(classes),dtype=np.float32)
            for j in range(1,len(classes)):
                diff = logits[benign,j]-logits[benign,0]
                z[j] = np.clip(-np.ceil(np.quantile(diff,q)*4)/4,-6,6)
            starts.append(z)
    candidates = []
    for initial in starts:
        offsets = improve(y,logits,classes,counts,blocked,initial)
        policy = dict(guarded=guarded,offsets=offsets.tolist(),classes=classes.tolist())
        yes,no = agreement_thresholds(y,logits,shared,classes,counts,blocked,offsets)
        policy["offsets"][0] = no
        policy["benign_if_confirmed"] = yes
        pred = decide(logits,shared,classes,policy)
        stats = {k:dict(flow=report(y,p,counts),pair=report(y,p,None))
                 for k,p in [("default",raw),("adjusted",pred)]}
        adj = stats["adjusted"]
        if adj["flow"]["fpr"]<=MAX_FPR and adj["pair"]["fpr"]<=MAX_PAIR_FPR:
            value = sum(w*(.75*adj[key]["macro_f1"]+.25*adj[key]["attack_detection_rate"])
                        for key,w in [("flow",.65),("pair",.35)]) - .0002*float(offsets[1:]@offsets[1:]) - .0001*(yes**2+no**2)
            candidates.append((value,policy,stats))
    if not candidates:
        raise RuntimeError("calibration limits not met")
    _,policy,stats=max(candidates,key=lambda item:item[0])
    return policy,stats


def improve(y,logits,classes,counts,blocked,initial):
    offsets = initial.copy()
    for step in range(3):
        old = offsets.copy()
        for index in range(len(classes)):
            adjusted = logits+offsets
            adjusted[:,index] = logits[:,index]
            row,fpr = objective(sweep(y,adjusted,classes,index,counts,blocked))
            pair,pair_fpr = objective(sweep(y,adjusted,classes,index,None,blocked))
            # Select for both volume and generalization across distinct pairs.
            value = .65*row+.35*pair-.0002*GRID**2
            feasible = (fpr<=MAX_FPR)&(pair_fpr<=MAX_PAIR_FPR)
            if not feasible.any():
                raise RuntimeError("No calibration candidate passed the false-alarm limits")
            offsets[index] = GRID[np.argmax(np.where(feasible,value,-np.inf))]
        if np.array_equal(old,offsets):
            break
    return offsets


def main():
    cfg = load_config(CONFIG)
    folder = shared_dir(cfg)/"refinement"
    for node in NODES:
        with np.load(local_dir(cfg,node)/"validation.npz") as d:
            policy,stats=calibrate(d["y"],d["scores"],d["shared"],d["classes"],d["counts"])
            print(node,policy,flush=True)
            policy["identity"]=json.loads(str(d["identity"]))
        for key,m in stats["adjusted"].items():
            print(key,*(round(m[k],5) for k in ("macro_f1","attack_detection_rate","fpr")),m["per_class_recall"],flush=True)
        (folder/(node+"_policy.json")).write_text(json.dumps(policy,indent=2))
        (folder/(node+"_validation.json")).write_text(json.dumps(stats,indent=2))


if __name__ == "__main__":
    main()
