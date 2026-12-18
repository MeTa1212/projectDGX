"""Verify the finished local pilot, including stored checkpoint bytes and round identities."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import load_config, NODES, shared_dir
from shared.model import get_parameters, load_checkpoint
from shared.data import load_split


def read(file):
    return json.loads(file.read_text())


def verify():
    cfg = load_config("pilot.yaml")
    out = shared_dir(cfg)
    protected = shared_dir(load_config("protected.yaml"))
    assert read(out / "compat_report.json")["all_passed"]
    splits = read(out / "split_audit.json")
    assert all(v == 0 for v in splits["exact_global_feature_overlap"].values())
    seen = set()
    for split in ("train", "val", "test"):
        current = set()
        for n in NODES:
            X, y = load_split(cfg, n, split)
            assert len(y) == splits[n][split]
            X[X == 0] = 0
            current.update(map(bytes, X))
        assert not seen.intersection(current)
        seen.update(current)
    with sqlite3.connect(out / "registry.sqlite") as db:
        for folder in (out, protected):
            events = [json.loads(line) for line in (folder / "logs/round_metrics.jsonl").read_text().splitlines()]
            run = hashlib.sha256(json.dumps(events, sort_keys=True).encode()).hexdigest()
            for e in events:
                assert e["failures"] == 0
                assert sorted(c["node"] for c in e["clients"]) == sorted(NODES)
                if e["type"] == "fit":
                    assert e["masked"] == (folder == protected)
                    total = sum(c["n_train"] for c in e["clients"])
                    for c in e["clients"]:
                        assert c["n_train"] == splits[c["node"]]["train"]
                        assert abs(c["weight"] - c["n_train"]/total) < 1e-10
                else:
                    assert all(c["split"] == "val" for c in e["clients"])
            records = db.execute("SELECT round,digest,checkpoint FROM models WHERE run=?", (run,)).fetchall()
            assert len(records) == len(events)//2 + 1
            assert db.execute("SELECT count(*) FROM audit WHERE run=?", (run,)).fetchone()[0] == len(events)
            for r, digest, checkpoint in records:
                assert hashlib.sha256(checkpoint).hexdigest() == digest
                assert checkpoint == (folder / f"checkpoints/global_round_{r:03}.pt").read_bytes()
            print(len(events)//2, "rounds checked,", len(records), "versions verified")
    assert "SSL is enabled" in (protected / "logs/server.log").read_text(errors="replace")
    weights = [get_parameters(load_checkpoint(p / "checkpoints/global_round_001.pt", cfg)[0])
               for p in (out, protected)]
    err = max(float(np.max(np.abs(a-b))) for a, b in zip(*weights))
    print("Maximum first-round weight difference", err)
    assert err < 1e-5
    ev = read(out / "results/eval_matrix.json")
    for node in NODES:
        assert ev["own_test"]["global"][node]["n"] == splits[node]["test"]
    assert (out / "dashboard.html").exists()
    print("Pilot verification passed")


if __name__ == "__main__":
    verify()
