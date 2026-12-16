"""Memory-bounded preprocessing for NF-ToN-IoT-v2."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils import (
    CLASS_INDEX, UNIFIED_CLASSES, ensure_dir,
    load_config, map_label, parse_args, set_seed
)


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def main():
    cfg = load_config(parse_args().config)
    set_seed(cfg["seed"])

    d = cfg["data"]
    paths = cfg["paths"]
    rng = np.random.default_rng(cfg["seed"])

    out = ensure_dir(paths["processed_dir"])
    art = ensure_dir(paths["artifacts_dir"])

    feature_names = json.loads(
        Path("iot_node/iot_features.json").read_text(encoding="utf-8")
    )

    cap = int(d.get("per_class_cap", 200000))
    chunk_rows = int(d["chunk_rows"])
    label_col = d["label_column"].upper()

    samples = {i: np.empty((0, len(feature_names)), dtype=np.float32)
               for i in range(len(UNIFIED_CLASSES))}
    priorities = {i: np.empty(0, dtype=np.float64)
                  for i in range(len(UNIFIED_CLASSES))}

    counts = np.zeros(len(UNIFIED_CLASSES), dtype=np.int64)
    unmapped = {}
    rows_read = 0

    print("Starting bounded-memory dataset processing...", flush=True)

    for chunk in pd.read_csv(
        paths["raw_csv"], chunksize=chunk_rows, low_memory=False
    ):
        chunk.columns = [c.strip().upper() for c in chunk.columns]
        rows_read += len(chunk)

        labels = chunk[label_col].map(map_label)

        missing = labels.isna()
        if missing.any():
            for name, count in chunk.loc[missing, label_col].astype(str).value_counts().items():
                unmapped[name] = unmapped.get(name, 0) + int(count)

        valid = labels.notna().to_numpy()
        if not valid.any():
            continue

        frame = chunk.loc[valid, feature_names]
        numeric = frame.apply(pd.to_numeric, errors="coerce")
        numeric = numeric.replace([np.inf, -np.inf], np.nan).fillna(0)

        # Prevent overflow before conversion to float32.
        numeric = numeric.clip(lower=-1e30, upper=1e30)
        X = np.sign(numeric.to_numpy(dtype=np.float64)) * np.log1p(
            np.abs(numeric.to_numpy(dtype=np.float64))
        )
        X = np.nan_to_num(X, nan=0.0, posinf=80.0, neginf=-80.0)
        X = X.astype(np.float32)

        y = labels.loc[valid].map(CLASS_INDEX).to_numpy(dtype=np.int64)

        for class_id in np.unique(y):
            mask = y == class_id
            new_X = X[mask]
            n_new = len(new_X)
            counts[class_id] += n_new

            new_scores = rng.random(n_new)
            combined_X = np.concatenate((samples[class_id], new_X), axis=0)
            combined_scores = np.concatenate((priorities[class_id], new_scores))

            if len(combined_scores) > cap:
                keep = np.argpartition(combined_scores, cap - 1)[:cap]
                samples[class_id] = combined_X[keep]
                priorities[class_id] = combined_scores[keep]
            else:
                samples[class_id] = combined_X
                priorities[class_id] = combined_scores

        if rows_read % (chunk_rows * 4) == 0:
            print(f"Read {rows_read:,} rows...", flush=True)

        max_rows = d.get("max_rows")
        if max_rows and rows_read >= int(max_rows):
            print(f"Smoke-test limit reached: {rows_read:,} rows", flush=True)
            break

    print(f"Finished reading {rows_read:,} rows.", flush=True)

    X_parts, y_parts = [], []
    sampled_counts = {}

    for class_id in range(len(UNIFIED_CLASSES)):
        Xc = samples[class_id]
        sampled_counts[UNIFIED_CLASSES[class_id]] = len(Xc)

        if len(Xc):
            X_parts.append(Xc)
            y_parts.append(np.full(len(Xc), class_id, dtype=np.int64))

    if not X_parts:
        raise RuntimeError("No recognised rows found. Check label mapping.")

    X = np.concatenate(X_parts)
    y = np.concatenate(y_parts)

    del X_parts, y_parts, samples, priorities

    present, present_counts = np.unique(y, return_counts=True)
    if len(present) < 2 or np.min(present_counts) < 10:
        raise RuntimeError("Insufficient samples in one or more present classes.")

    seed = cfg["seed"]
    test_total = d["val_size"] + d["test_size"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_total, stratify=y, random_state=seed
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=d["test_size"] / test_total,
        stratify=y_temp,
        random_state=seed
    )

    del X, y, X_temp, y_temp

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    np.savez_compressed(out / "train.npz", X=X_train, y=y_train)
    np.savez_compressed(out / "val.npz", X=X_val, y=y_val)
    np.savez_compressed(out / "test.npz", X=X_test, y=y_test)

    joblib.dump(scaler, art / "scaler.joblib")
    (art / "feature_names.json").write_text(
        json.dumps(feature_names, indent=2), encoding="utf-8"
    )

    stats = {
        "rows_read": int(rows_read),
        "n_features": len(feature_names),
        "unified_classes": UNIFIED_CLASSES,
        "original_class_counts": {
            UNIFIED_CLASSES[i]: int(counts[i])
            for i in range(len(UNIFIED_CLASSES))
        },
        "sampled_class_counts": sampled_counts,
        "split_sizes": {
            "train": len(y_train),
            "validation": len(y_val),
            "test": len(y_test)
        },
        "train_class_counts": {
            UNIFIED_CLASSES[int(i)]: int(n)
            for i, n in zip(*np.unique(y_train, return_counts=True))
        },
        "unmapped_labels": unmapped,
        "sampling_method": "Per-class uniform random priority sampling",
        "per_class_cap": cap
    }

    (art / "preprocess_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )

    print(json.dumps(stats, indent=2))
    print("\nPREPROCESSING COMPLETE")


if __name__ == "__main__":
    main()
