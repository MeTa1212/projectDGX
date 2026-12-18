"""FINAL evaluation on TEST data: standalone models vs the global (federated) model, at every node.

    python experiments/evaluate_models.py [--config ...] [--global-checkpoint path] [--label flower]

Test data is used here only, never for training or for choosing the number of rounds.
It computes, with the same metric definitions everywhere:
  - own_test:   each node's standalone model and the global model on that node's own test set
  - cross_node: every model on every node's test set (macro-F1)
  - locally_unseen: for each node, the classes it has NO training examples for. Recall on those
                    classes (counts pooled from the other nodes) for its standalone model vs the global model.

Note: the pooled/cross-node parts are an EVALUATION experiment. In a real deployment you would evaluate where
the data lives and share only metrics.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from shared.config import NODES, load_config, shared_dir, sub_dir
from shared.data import load_split
from shared.metrics import evaluate_arrays
from shared.model import load_checkpoint
from shared.schema import UNIFIED_CLASSES


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="federated_config.yaml")
    p.add_argument("--global-checkpoint", default=None)
    p.add_argument("--label", default="flower", help="name recorded in the results (e.g. flower or inprocess)")
    a = p.parse_args()
    cfg = load_config(a.config)
    device = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    gpath = Path(a.global_checkpoint) if a.global_checkpoint else shared_dir(cfg) / "checkpoints" / "global_latest.pt"
    global_model, gck = load_checkpoint(gpath, cfg)
    models = {"global": global_model}
    for n in NODES:
        models[f"standalone_{n}"], _ = load_checkpoint(shared_dir(cfg) / "standalone" / f"{n}.pt", cfg)

    train_classes = {n: set(np.flatnonzero(np.bincount(load_split(cfg, n, "train")[1]))) for n in NODES}
    own = {"standalone": {}, "global": {}}
    cross = {m: {} for m in models}
    reports = {}
    for n in NODES:
        X, y = load_split(cfg, n, "test")
        reports[n] = {}
        for m, mod in models.items():
            metrics = evaluate_arrays(mod, X, y, device)
            reports[n][m] = metrics
            cross[m][n] = metrics["macro_f1"]
        own["standalone"][n] = reports[n][f"standalone_{n}"]
        own["global"][n] = reports[n]["global"]
        del X, y

    # Derive pooled unseen-class recall from summaries. No cross-site array concatenation.
    unseen = {}
    for i in NODES:
        unseen[i] = {}
        for c, label in enumerate(UNIFIED_CLASSES):
            if c == 0 or c in train_classes[i]:
                continue
            entry = {}
            for kind, key in (("standalone", f"standalone_{i}"), ("global", "global")):
                total = exact = flagged = 0
                for j in NODES:
                    if i == j:
                        continue
                    cm = reports[j][key]["confusion"]
                    names = cm["labels"]
                    if label not in names:
                        continue
                    pos = names.index(label)
                    row = cm["matrix"][pos]
                    total += sum(row)
                    exact += row[pos]
                    flagged += sum(row) - (row[names.index("Benign")] if "Benign" in names else 0)
                if total:
                    entry.update(n_flows=total)
                    entry[kind + "_recall"] = exact / total
                    entry[kind + "_flagged_attack"] = flagged / total
            if entry:
                unseen[i][label] = entry

    out = {"device": str(device), "label": a.label, "global_checkpoint": str(gpath), "global_round": int(gck.get("round", -1)),
           "own_test": own, "cross_node_macro_f1": cross, "locally_unseen_classes": unseen}
    path = sub_dir(cfg, "results") / "eval_matrix.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"evaluated global model '{a.label}' (round {out['global_round']}) and {len(NODES)} standalone models on test data")
    print(f"saved {path}\nnext: python experiments/compare_results.py")


if __name__ == "__main__":
    main()
