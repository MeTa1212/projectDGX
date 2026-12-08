"""Print a quick report on the raw CSV: columns, label counts, bad values, label mapping.

Run this first on the real download:
    python src/inspect_data.py --config config.yaml [--max-rows 2000000]
"""
import argparse
from collections import Counter

import numpy as np
import pandas as pd

from utils import load_config, map_label


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--max-rows", type=int, default=None)
    a = p.parse_args()
    cfg = load_config(a.config)
    d = cfg["data"]
    label_col = d["label_column"].upper()

    counts, nan_total, inf_total, rows = Counter(), 0, 0, 0
    first = True
    for chunk in pd.read_csv(cfg["paths"]["raw_csv"], chunksize=d["chunk_rows"], low_memory=False,
                             nrows=a.max_rows):
        chunk.columns = [c.strip().upper() for c in chunk.columns]
        if first:
            print(f"Columns ({len(chunk.columns)}):")
            print(", ".join(chunk.columns))
            print("\nDtypes of first chunk:")
            print(chunk.dtypes.value_counts().to_string())
            if label_col not in chunk.columns:
                raise SystemExit(f"Label column '{label_col}' not found. Fix label_column in the config.")
            first = False
        counts.update(chunk[label_col].astype(str).tolist())
        num = chunk.select_dtypes(include=[np.number])
        nan_total += int(num.isna().sum().sum())
        inf_total += int(np.isinf(num.to_numpy(dtype="float64", na_value=0)).sum())
        rows += len(chunk)

    print(f"\nRows read: {rows:,}   NaN cells: {nan_total:,}   inf cells: {inf_total:,}")
    print(f"\n{'Raw label':35s} {'Count':>12s}   ->  Unified class")
    unmapped = 0
    for lab, n in counts.most_common():
        m = map_label(lab)
        unmapped += n if m is None else 0
        print(f"{lab:35s} {n:12,d}   ->  {m}")
    if unmapped:
        print(f"\nWARNING: {unmapped:,} rows have unmapped labels and will be dropped. "
              "Edit map_label() in src/utils.py.")
    else:
        print("\nAll labels mapped.")


if __name__ == "__main__":
    main()
