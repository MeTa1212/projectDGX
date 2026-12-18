"""Print and save the standalone-vs-federated comparison (reads results/eval_matrix.json).

    python experiments/compare_results.py [--config federated_config.yaml]

Reports every client separately: an average over clients can hide a weak client (roadmap evaluation discipline).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.config import NODES, load_config, sub_dir
from shared.schema import UNIFIED_CLASSES


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def f(x, pct=False):
    return "n/a" if x is None else (f"{100 * x:.1f}%" if pct else f"{x:.4f}")


def delta(a, b):
    return "n/a" if a is None or b is None else f"{b - a:+.4f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="federated_config.yaml")
    cfg = load_config(p.parse_args().config)
    res_dir = sub_dir(cfg, "results")
    ev = json.loads((res_dir / "eval_matrix.json").read_text())
    lab = {n: cfg["nodes"][n]["label"] for n in NODES}
    parts = [f"# Standalone vs federated (global model '{ev['label']}', round {ev['global_round']}), TEST data\n"]

    rows = []
    for n in NODES:
        s, g = ev["own_test"]["standalone"][n], ev["own_test"]["global"][n]
        for name, key, pct in (("macro-F1", "macro_f1", False), ("accuracy", "accuracy", False), ("Attack detection", "attack_detection_rate", False), ("FPR", "fpr", False)):
            rows.append([lab[n], name, f(s[key]), f(g[key]), delta(s[key], g[key])])
    parts += ["## 1. Each node's own test set\n", table(["Node", "Metric", "Standalone", "Global (FL)", "Change"], rows), ""]

    rows = []
    for n in NODES:
        s, g = ev["own_test"]["standalone"][n]["per_class_recall"], ev["own_test"]["global"][n]["per_class_recall"]
        sup = ev["own_test"]["global"][n]["per_class_support"]
        for c in s:
            rows.append([lab[n], c, str(sup[c]), f(s[c]), f(g[c]), delta(s[c], g[c])])
    parts += ["## 2. Per-class recall on each node's own test set\n",
              table(["Node", "Class", "Support", "Standalone", "Global (FL)", "Change"], rows), ""]

    rows = []
    for n in NODES:
        for c, v in ev["locally_unseen_classes"][n].items():
            rows.append([lab[n], c, str(v["n_flows"]), f(v["standalone_recall"], True), f(v["global_recall"], True),
                         f(v["standalone_flagged_attack"], True), f(v["global_flagged_attack"], True)])
    parts += ["## 3. Classes a node has NO local training examples for (test flows pooled from other nodes)\n",
              "Recall = flows labelled with the exact class. 'Flagged' = flows predicted as any attack (not Benign).\n",
              table(["Node", "Class", "Flows", "Standalone recall", "Global recall", "Standalone flagged", "Global flagged"], rows),
              "\nThe global model has seen these classes at OTHER nodes. This measures locally-unseen attacks, "
              "not true zero-days (attacks no node has ever seen).\n"]

    rows = []
    for m, per in ev["cross_node_macro_f1"].items():
        rows.append([m] + [f(per[n]) for n in NODES])
    parts += ["## 4. Macro-F1 of every model on every node's test set\n", table(["Model"] + [lab[n] for n in NODES], rows), ""]

    text = "\n".join(parts)
    (res_dir / "comparison.md").write_text(text)
    print(text)
    print(f"\nsaved {res_dir / 'comparison.md'}")


if __name__ == "__main__":
    main()
