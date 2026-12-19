"""Import completed runs into the local registry and generate an offline dashboard."""
import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import NODES, load_config, shared_dir


def read(path):
    return json.loads(path.read_text())


def register(db, base, cfg):
    events = [json.loads(line) for line in (base / "logs/round_metrics.jsonl").read_text().splitlines()]
    rounds = read(base / "logs/run_summary.json")["rounds"]
    if [(x["round"], x["type"]) for x in events] != [
            (r, kind) for r in range(1, rounds + 1) for kind in ("fit", "evaluate")]:
        raise ValueError("incomplete round history")
    for x in events:
        if x["failures"] or sorted(c["node"] for c in x["clients"]) != sorted(NODES):
            raise ValueError("invalid client participation")
    run = hashlib.sha256(json.dumps(events, sort_keys=True).encode()).hexdigest()
    models = []
    for r in range(rounds + 1):
        data = (base / f"checkpoints/global_round_{r:03}.pt").read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        models.append(digest)
        db.execute("INSERT OR IGNORE INTO models VALUES(?,?,?,?)", (run, r, digest, data))
        stored, = db.execute("SELECT digest FROM models WHERE run=? AND round=?", (run, r)).fetchone()
        if digest != stored:
            raise ValueError("checkpoint changed after registration")
    for event in events:
        db.execute("INSERT OR IGNORE INTO audit VALUES(?,?,?,?,CURRENT_TIMESTAMP)",
                   (run, event["round"], event["type"], json.dumps(event)))
    for client in events[0]["clients"]:
        n = client["node"]
        db.execute("INSERT OR IGNORE INTO clients VALUES(?,?,?,?)",
                   (run, n, cfg["nodes"][n]["label"], client["n_train"]))
    return dict(id=run, models=models, events=events)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="pilot.yaml")
    cfg = load_config(p.parse_args().config)
    base = shared_dir(cfg)
    with sqlite3.connect(base / "registry.sqlite") as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS models(run TEXT, round INTEGER, digest TEXT, checkpoint BLOB,
          PRIMARY KEY(run,round));
        CREATE TABLE IF NOT EXISTS audit(run TEXT, round INTEGER, kind TEXT, event TEXT, imported TEXT,
          PRIMARY KEY(run,round,kind));
        CREATE TABLE IF NOT EXISTS clients(run TEXT, node TEXT, label TEXT, n_train INTEGER,
          PRIMARY KEY(run,node));
        """)
        runs = [register(db, base, cfg)]
        for path in sorted((base / "protected").glob("*/logs/run_summary.json")):
            runs.append(register(db, path.parents[1], cfg))
    ev = read(base / "results/eval_matrix.json")
    if ev["global_round"] != len(runs[0]["models"]) - 1:
        raise ValueError("evaluation belongs to a different round")
    report = dict(runs=runs, own=ev["own_test"], research=read(base / "results/research.json") if (base / "results/research.json").exists() else {},
                  classes={n: d["info"]["classes_present"]["train"]
                           for n, d in read(base / "compat_report.json")["nodes"].items()})
    opt = base / "optimization"
    if (opt / "test.json").exists():
        trials = read(opt / "test.json")
        decisions = read(opt / "selected/decisions.json")
        for n in NODES:
            if trials[n]["fedavg"]["confusion"] != ev["own_test"]["global"][n]["confusion"]:
                raise ValueError("optimization baseline mismatch")
        report.update(trials=trials, decisions=decisions)
        if (opt / "iot_diagnostic.json").exists():
            report["diagnostic"] = read(opt / "iot_diagnostic.json")
    refinement = base / "refinement/test.json"
    if refinement.exists():
        results = read(refinement)
        for n in NODES:
            if results[n]["fedavg"]["flow"]["confusion"] != ev["own_test"]["global"][n]["confusion"]:
                raise ValueError("Refinement baseline mismatch")
        report.update(refinement=results)
    external = base / "bot_report.json"
    if external.exists():
        bot = read(external)
        identity = bot["identity"]
        files = [(base / "refinement/iot.ubj", identity["tree_sha256"]),
                 (base / "global_scaler.json", identity["scaler_sha256"]),
                 (base / "refinement/iot_policy.json", bot["policy_sha256"])]
        if (identity["global_sha256"] != runs[0]["models"][-1] or identity["node"] != "iot"
                or any(hashlib.sha256(path.read_bytes()).hexdigest() != sha for path, sha in files)):
            raise ValueError("External evaluation belongs to different model files")
        report["external"] = bot
    template = Path(__file__).with_name("template.html").read_text(encoding="utf-8-sig")
    template = template.replace("__COHORT__", "Full datasets on GPU" if cfg.get("storage") == "mapped" else "Sampled pilot" if base.name == "pilot" else "Local experiment")
    payload = json.dumps(report, allow_nan=False).replace("<", r"\u003c")
    out = base / "dashboard.html"
    out.write_text(template.replace("__REPORT__", payload), encoding="utf-8")
    print(out, len(runs), "registered runs")


if __name__ == "__main__":
    main()
