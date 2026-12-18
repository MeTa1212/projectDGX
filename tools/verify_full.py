"""Verify the full run from its aggregate counts, model versions and per-round records."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import load_config, shared_dir, NODES


def verify():
    cfg = load_config("federated_artifacts/full/config.yaml")
    folder = shared_dir(cfg)
    def read(path):
        return json.loads((folder/path).read_text())
    audit = read("split_audit.json")
    raw = read("data_report.json")
    standalone = read("results/standalone.json")
    ev = read("results/eval_matrix.json")
    rounds = cfg["federated"]["rounds"]
    assert read("compat_report.json")["all_passed"]
    assert ev["global_round"] == rounds and ev["device"] == "cuda"
    assert standalone["total_epochs"] == rounds * cfg["federated"]["local_epochs"]
    for split in ("train", "val", "test"):
        assert not audit[split]["overlap_with_previous"]
        assert sum(raw[n]["splits"][split]["rows"] for n in NODES) == audit[split]["rows"]
    for n in NODES:
        local = standalone["nodes"][n]
        counts = raw[n]["splits"]
        assert local["n_train"] == counts["train"]["rows"]
        assert local["device"].startswith("cuda")
        assert local["val"]["n"] == counts["val"]["rows"]
        for method in ("standalone", "global"):
            test = ev["own_test"][method][n]
            assert test["n"] == counts["test"]["rows"]
            assert test["per_class_support"] == {k:v for k,v in counts["test"]["counts"].items() if v}
            assert sum(map(sum, test["confusion"]["matrix"])) == test["n"]
        assert ev["own_test"]["standalone"][n]["confusion"] == local["test"]["confusion"]
    events = [json.loads(line) for line in (folder/"logs/round_metrics.jsonl").read_text().splitlines()]
    assert [(e["round"], e["type"]) for e in events] == [(r,k) for r in range(1,rounds+1) for k in ("fit","evaluate")]
    for event in events:
        assert not event["failures"] and sorted(c["node"] for c in event["clients"]) == sorted(NODES)
        for c in event["clients"]:
            sizes = raw[c["node"]]["splits"]
            if event["type"] == "fit":
                assert c["device"].startswith("cuda") and c["n_train"] == sizes["train"]["rows"]
                assert abs(c["weight"] - c["n_train"]/audit["train"]["rows"]) < 1e-10
            else:
                assert c["split"] == "val" and c["num_examples"] == sizes["val"]["rows"]
    run = hashlib.sha256(json.dumps(events, sort_keys=True).encode()).hexdigest()
    with sqlite3.connect(folder/"registry.sqlite") as db:
        entries = db.execute("SELECT round, digest, checkpoint FROM models WHERE run=?", (run,)).fetchall()
        assert len(entries) == rounds+1
        for r, digest, data in entries:
            assert hashlib.sha256(data).hexdigest() == digest
            assert data == (folder/f"checkpoints/global_round_{r:03d}.pt").read_bytes()
    assert (folder/"checkpoints/global_latest.pt").read_bytes() == (folder/f"checkpoints/global_round_{rounds:03d}.pt").read_bytes()
    print("Full run verified", rounds, "rounds,", rounds*len(NODES), "CUDA updates,", len(entries), "model versions")


if __name__ == "__main__":
    verify()
