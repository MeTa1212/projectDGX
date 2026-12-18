"""Config loading. All paths in the config are relative to the folder that holds the config file."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
NODES = ["bank", "campus", "iot"]          # fixed order: the index is used to derive per-node seeds


def load_config(path="federated_config.yaml"):
    p = Path(path)
    if not p.exists() and not p.is_absolute():
        p = ROOT / path
    with open(p, encoding="utf-8-sig") as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = p.resolve().parent
    return cfg


def node_dirs(cfg, node):
    n = cfg["nodes"][node]
    root = cfg["_root"]
    return {k: root / n[k] for k in ("processed_dir", "global_dir", "artifacts_dir")}


def shared_dir(cfg):
    d = cfg["_root"] / cfg["paths"]["shared_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def sub_dir(cfg, name):
    d = shared_dir(cfg) / name
    d.mkdir(parents=True, exist_ok=True)
    return d
