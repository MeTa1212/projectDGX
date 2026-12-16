"""Baselines: Logistic Regression and XGBoost on the same split as the MLP.

    python src/baselines.py --config config.yaml
These are NOT part of the federated system; they only give reference scores.
"""
import json
import time

import numpy as np

from utils import compute_metrics, ensure_dir, get_classes, holdout_detection_rate, load_config, \
    make_targets, parse_args, set_seed


def report(name, y_te, pred, classes, holdout_pred, store):
    m = compute_metrics(y_te, pred, classes)
    if holdout_pred is not None:
        m["unseen_attack_detection_rate"] = holdout_detection_rate(holdout_pred)
    store[name] = m
    print(f"\n== {name} ==")
    print(f"macro-F1 {m['macro_f1']:.4f}   accuracy {m['accuracy']:.4f}   FPR {m['false_positive_rate']:.4f}")
    print("per-class recall:", {k: round(v, 3) for k, v in m["per_class_recall"].items()})
    if holdout_pred is not None:
        print(f"unseen-attack detection rate: {m['unseen_attack_detection_rate']:.4f}")


def main():
    cfg = load_config(parse_args().config)
    seed = cfg["seed"]
    set_seed(seed)
    task = cfg["train"]["task"]
    classes = get_classes(task)
    proc, b = cfg["paths"]["processed_dir"], cfg["baselines"]

    tr, va, te = (np.load(f"{proc}/{s}.npz") for s in ("train", "val", "test"))
    X_tr, y_tr = tr["X"], make_targets(tr["y"], task)
    X_va, y_va = va["X"], make_targets(va["y"], task)
    X_te, y_te = te["X"], make_targets(te["y"], task)
    try:
        ho = np.load(f"{proc}/holdout.npz")
        X_ho = ho["X"]
    except FileNotFoundError:
        X_ho = None
    results = {}

    # ---- Logistic Regression (subsampled: it is only a floor) ----
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X_tr))[:b["lr_max_rows"]]
    t0 = time.time()
    lr = LogisticRegression(max_iter=200, class_weight="balanced").fit(X_tr[idx], y_tr[idx])
    print(f"logistic regression trained in {time.time() - t0:.1f}s")
    report("logistic_regression", y_te, lr.predict(X_te), classes,
           None if X_ho is None else lr.predict(X_ho), results)

    # ---- XGBoost (GPU if available) ----
    try:
        import xgboost as xgb
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
        present = np.unique(y_tr)                 # XGBoost needs labels 0..k-1 without gaps
        ytr_m, yva_m = np.searchsorted(present, y_tr), np.searchsorted(present, np.clip(y_va, present[0], present[-1]))
        counts = np.bincount(ytr_m)
        w = ((counts.sum() / (len(counts) * counts)) ** 0.5)[ytr_m]
        t0 = time.time()
        clf = xgb.XGBClassifier(n_estimators=b["xgb_estimators"], max_depth=b["xgb_max_depth"],
                                learning_rate=0.1, tree_method="hist", device=device,
                                early_stopping_rounds=20, random_state=seed)
        keep_va = np.isin(y_va, present)
        clf.fit(X_tr, ytr_m, sample_weight=w, eval_set=[(X_va[keep_va], yva_m[keep_va])], verbose=False)
        print(f"xgboost ({device}) trained in {time.time() - t0:.1f}s")
        pred = lambda X: present[clf.predict(X)]
        report("xgboost", y_te, pred(X_te), classes, None if X_ho is None else pred(X_ho), results)
    except ImportError:
        print("xgboost not installed; skipping")

    art = ensure_dir(cfg["paths"]["artifacts_dir"])
    (art / "baselines.json").write_text(json.dumps(results, indent=2))
    print(f"\nsaved {art / 'baselines.json'}")


if __name__ == "__main__":
    main()
