"""Clean the raw NetFlow CSV, map labels, split, scale, and save arrays.

    python src/preprocess.py --config config.yaml

Outputs (processed_dir): train.npz, val.npz, test.npz, holdout.npz (optional)
Outputs (artifacts_dir): scaler.joblib, feature_names.json, preprocess_stats.json
"""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils import CLASS_INDEX, UNIFIED_CLASSES, ensure_dir, load_config, map_label, parse_args, set_seed

MIN_CLASS_ROWS = 20  # classes rarer than this cannot be split reliably


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def main():
    cfg = load_config(parse_args().config)
    seed = cfg["seed"]
    set_seed(seed)
    d = cfg["data"]
    out = ensure_dir(cfg["paths"]["processed_dir"])
    art = ensure_dir(cfg["paths"]["artifacts_dir"])
    rng = np.random.default_rng(seed)

    label_col = d["label_column"].upper()
    skip = {c.upper() for c in d["drop_columns"]} | {label_col, d["binary_label_column"].upper()}

    parts, unmapped = [], {}
    rows_read = 0
    for chunk in pd.read_csv(cfg["paths"]["raw_csv"], chunksize=d["chunk_rows"], low_memory=False):
        chunk.columns = [c.strip().upper() for c in chunk.columns]
        rows_read += len(chunk)
        labels = chunk[label_col].map(map_label)
        for k, v in chunk.loc[labels.isna(), label_col].astype(str).value_counts().items():
            unmapped[k] = unmapped.get(k, 0) + int(v)
        ok = labels.notna().to_numpy()
        chunk, labels = chunk[ok], labels[ok]

        feats = chunk[[c for c in chunk.columns if c not in skip]]
        feats = (feats.apply(pd.to_numeric, errors="coerce")
                      .replace([np.inf, -np.inf], np.nan)
                      .fillna(0)
                      .astype("float64")
                      .apply(signed_log)
                      .astype("float32"))
        feats["__y"] = labels.map(CLASS_INDEX).to_numpy(dtype="int64")

        if d["benign_keep_frac"] < 1.0:
            keep = (feats["__y"].to_numpy() != 0) | (rng.random(len(feats)) < d["benign_keep_frac"])
            feats = feats[keep]
        parts.append(feats)
        print(f"  read {rows_read:,} rows", flush=True)

    df = pd.concat(parts, ignore_index=True)
    del parts
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {n0 - len(df):,} duplicate rows")

    # hard cap on benign flows
    benign_idx = np.flatnonzero(df["__y"].to_numpy() == 0)
    if len(benign_idx) > d["benign_cap"]:
        drop = rng.choice(benign_idx, size=len(benign_idx) - d["benign_cap"], replace=False)
        df = df.drop(index=drop).reset_index(drop=True)

    # optional held-out attack for the unseen-attack test
    holdout_df = None
    if d.get("holdout_attack"):
        h = CLASS_INDEX[d["holdout_attack"]]
        mask = df["__y"].to_numpy() == h
        holdout_df, df = df[mask], df[~mask].reset_index(drop=True)
        print(f"Held out '{d['holdout_attack']}': {len(holdout_df):,} flows")

    # drop classes too rare to split
    counts = np.bincount(df["__y"].to_numpy(), minlength=len(UNIFIED_CLASSES))
    rare = [i for i, n in enumerate(counts) if 0 < n < MIN_CLASS_ROWS]
    if rare:
        print("WARNING dropping very rare classes:", [UNIFIED_CLASSES[i] for i in rare])
        df = df[~df["__y"].isin(rare)].reset_index(drop=True)

    feature_names = [c for c in df.columns if c != "__y"]
    X = df[feature_names].to_numpy(dtype="float32")
    y = df["__y"].to_numpy(dtype="int64")
    del df

    if d.get("group_features"):
        # Hash canonical pre-scaling features only. Conflicting labels and repeats
        # stay together, including across clients that share the same schema/seed.
        X = X.copy()
        X[X == 0] = 0  # canonicalize negative zero
        salt = int(seed).to_bytes(8, "little")
        def bucket(row):
            digest = hashlib.blake2b(row.tobytes(), digest_size=8, salt=salt).digest()
            return int.from_bytes(digest, "little") / 2**64
        u = np.fromiter((bucket(row) for row in X.astype("<f4", copy=False)), float)
        test = u < d["test_size"]
        val = ~test & (u < d["test_size"] + d["val_size"])
        train = ~(test | val)
        X_tr, y_tr = X[train], y[train]
        X_val, y_val = X[val], y[val]
        X_te, y_te = X[test], y[test]
    else:
        test_total = d["val_size"] + d["test_size"]
        X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=test_total, stratify=y, random_state=seed)
        X_val, X_te, y_val, y_te = train_test_split(
            X_tmp, y_tmp, test_size=d["test_size"] / test_total, stratify=y_tmp, random_state=seed)

    # signed log tames huge byte/packet counts; scaler is fit on TRAIN ONLY
    scaler = StandardScaler().fit(X_tr)
    X_tr, X_val, X_te = (scaler.transform(a).astype("float32") for a in (X_tr, X_val, X_te))

    np.savez(out / "train.npz", X=X_tr, y=y_tr)
    np.savez(out / "val.npz", X=X_val, y=y_val)
    np.savez(out / "test.npz", X=X_te, y=y_te)
    if holdout_df is not None and len(holdout_df):
        Xh = scaler.transform(holdout_df[feature_names].to_numpy(dtype="float32")).astype("float32")
        np.savez(out / "holdout.npz", X=Xh, y=holdout_df["__y"].to_numpy(dtype="int64"))

    joblib.dump(scaler, art / "scaler.joblib")
    (art / "feature_names.json").write_text(json.dumps(feature_names, indent=2))
    stats = {
        "rows_read": rows_read,
        "unmapped_labels": unmapped,
        "n_features": len(feature_names),
        "split_sizes": {"train": len(y_tr), "val": len(y_val), "test": len(y_te)},
        "class_counts_train": {UNIFIED_CLASSES[i]: int(n) for i, n in enumerate(np.bincount(y_tr, minlength=len(UNIFIED_CLASSES))) if n},
    }
    (art / "preprocess_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
