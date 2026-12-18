"""PHASE 1 GATE: check that Bank, Campus and IoT are compatible BEFORE any federated averaging.

    python tools/check_compatibility.py [--config federated_config.yaml]

For every node it checks, against the canonical definitions in shared/:
  1. feature_names.json: the exact ordered feature list
  2. model.pt: class list and order, input/output size, architecture settings
  3. state dict: parameter keys, shapes and dtypes; strict-loads the node's weights into the canonical model
  4. data arrays: column count, dtype, label range, which classes exist locally
  5. scaling: reports how far each node's own scaler differs (informational; see tools/make_global_scaler.py)
Writes federated_artifacts/compat_report.json. Exit code 0 = all hard checks passed, 1 = at least one failed.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import torch

from shared.config import NODES, load_config, node_dirs, shared_dir
from shared.model import build_model, state_signature
from shared.schema import FEATURES, N_CLASSES, N_FEATURES, UNIFIED_CLASSES


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return f"first difference at position {i}: node has '{x}', schema has '{y}'"
    return f"lengths differ: node has {len(a)}, schema has {len(b)}"


def check_node(cfg, node, ref_sig, ref_model):
    d = node_dirs(cfg, node)
    checks, info = [], {}

    def add(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    # 1. features
    fp = d["artifacts_dir"] / "feature_names.json"
    if fp.exists():
        feats = json.loads(fp.read_text(encoding="utf-8-sig"))
        add("feature names and order match schema", feats == FEATURES,
            "" if feats == FEATURES else first_diff(feats, FEATURES))
        info["n_features"] = len(feats)
    else:
        add("feature_names.json present", False, f"missing: {fp}")

    # 2/3. checkpoint
    mp = d["artifacts_dir"] / "model.pt"
    if mp.exists():
        ck = torch.load(mp, map_location="cpu", weights_only=True)
        add("class list and order match schema", ck.get("classes") == UNIFIED_CLASSES,
            "" if ck.get("classes") == UNIFIED_CLASSES else f"node classes: {ck.get('classes')}")
        add("input size is %d" % N_FEATURES, ck.get("in_dim") == N_FEATURES, f"in_dim={ck.get('in_dim')}")
        add("output size is %d" % N_CLASSES, ck.get("n_classes") == N_CLASSES, f"n_classes={ck.get('n_classes')}")
        add("hidden layers and dropout match config",
            list(ck.get("hidden", [])) == list(cfg["model"]["hidden"]) and
            abs(float(ck.get("dropout", -1)) - float(cfg["model"]["dropout"])) < 1e-9,
            f"node: hidden={ck.get('hidden')} dropout={ck.get('dropout')}")
        sig = state_signature(ck["state_dict"])
        add("state-dict keys, shapes and dtypes match", sig == ref_sig,
            "" if sig == ref_sig else f"node: {sig[:2]}... vs reference: {ref_sig[:2]}...")
        try:
            build_model(cfg).load_state_dict(ck["state_dict"], strict=True)
            add("strict load into canonical model", True)
        except Exception as e:  # noqa: BLE001
            add("strict load into canonical model", False, str(e).splitlines()[0][:200])
    else:
        add("model.pt present", False, f"missing: {mp}")

    # 4. arrays
    classes_present = {}
    for split in ("train", "val", "test"):
        ap = d["processed_dir"] / f"{split}.npz"
        if not ap.exists():
            add(f"{split}.npz present", False, f"missing: {ap}")
            continue
        a = np.load(ap)
        X, y = a["X"], a["y"]
        ok = X.ndim == 2 and X.shape[1] == N_FEATURES and X.dtype == np.float32 \
            and y.ndim == 1 and len(y) == len(X) and len(y) > 0 and y.dtype == np.int64 and y.min() >= 0 and y.max() < N_CLASSES and np.isfinite(X).all()
        add(f"{split} array valid ({N_FEATURES} cols, float32, labels 0..{N_CLASSES - 1}, finite)", ok,
            f"shape={X.shape} dtype={X.dtype} labels={int(y.min())}..{int(y.max())}")
        classes_present[split] = {UNIFIED_CLASSES[c]: int(n) for c, n in enumerate(np.bincount(y, minlength=N_CLASSES)) if n}
    info["classes_present"] = classes_present
    if "train" in classes_present:
        info["classes_absent_locally"] = [c for c in UNIFIED_CLASSES if c not in classes_present["train"]]

    # 5. scaler (informational)
    sp = d["artifacts_dir"] / "scaler.joblib"
    if sp.exists():
        sc = joblib.load(sp)
        info["scaler"] = {"n_features_in": int(getattr(sc, "n_features_in_", -1)),
                          "n_samples_seen": int(np.max(np.asarray(sc.n_samples_seen_))),
                          "mean_": np.asarray(sc.mean_).tolist(), "scale_": np.asarray(sc.scale_).tolist()}
        add("scaler has %d features" % N_FEATURES, info["scaler"]["n_features_in"] == N_FEATURES,
            f"n_features_in_={info['scaler']['n_features_in']}")
    else:
        add("scaler.joblib present", False, f"missing: {sp}")
    return checks, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="federated_config.yaml")
    cfg = load_config(p.parse_args().config)
    ref_model = build_model(cfg)
    ref_sig = state_signature(ref_model)
    report, failed = {}, 0
    print(f"canonical schema: {N_FEATURES} features, {N_CLASSES} classes, model "
          f"{cfg['model']['hidden']} dropout {cfg['model']['dropout']}\n")
    for node in NODES:
        checks, info = check_node(cfg, node, ref_sig, ref_model)
        report[node] = {"checks": checks, "info": {k: v for k, v in info.items() if k != "scaler"}}
        report[node]["info"]["scaler_summary"] = (
            {"n_samples_seen": info["scaler"]["n_samples_seen"]} if "scaler" in info else None)
        print(f"== {cfg['nodes'][node]['label']} ==")
        for c in checks:
            print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['check']}" + (f"  ({c['detail']})" if c["detail"] and not c["ok"] else ""))
            failed += 0 if c["ok"] else 1
        if info.get("classes_absent_locally") is not None:
            print(f"  classes with no local training examples: {info['classes_absent_locally']}")
        info_all = report[node]
        info_all["_scaler_raw"] = info.get("scaler")
    # informational: client-specific scaling differences
    scal = {n: report[n]["_scaler_raw"] for n in NODES if report[n].get("_scaler_raw")}
    if len(scal) == len(NODES):
        means = np.array([scal[n]["mean_"] for n in NODES])
        spread = np.abs(means.max(0) - means.min(0))
        print(f"\nscaling: each node fitted its own scaler (largest gap between nodes in one feature's mean: "
              f"{spread.max():.3f}). Run tools/make_global_scaler.py so every client shares ONE scaling.")
    for n in NODES:
        report[n].pop("_scaler_raw", None)
    out = shared_dir(cfg) / "compat_report.json"
    out.write_text(json.dumps({"all_passed": failed == 0, "failed_checks": failed, "nodes": report}, indent=2))
    print(f"\n{'ALL HARD CHECKS PASSED' if failed == 0 else str(failed) + ' CHECK(S) FAILED. Do not start FedAvg.'}  "
          f"(report: {out})")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
