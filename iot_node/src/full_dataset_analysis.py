import pandas as pd
from collections import Counter
from pathlib import Path

DATASET = Path("iot_node/data/raw/NF-ToN-IoT-v2.csv")
CHUNK_SIZE = 500_000

attack_counts = Counter()
binary_counts = Counter()
total_rows = 0

print("Starting full IoT dataset analysis...")

for i, chunk in enumerate(
    pd.read_csv(
        DATASET,
        usecols=["Attack", "Label"],
        chunksize=CHUNK_SIZE,
        low_memory=False
    ), 1
):
    total_rows += len(chunk)

    attack_counts.update(
        chunk["Attack"].astype(str).str.strip().value_counts().to_dict()
    )

    binary_counts.update(
        chunk["Label"].value_counts().to_dict()
    )

    print(f"Processed {total_rows:,} rows", flush=True)

print("\n" + "=" * 60)
print("COMPLETE DATASET ATTACK DISTRIBUTION")
print("=" * 60)

for attack, count in attack_counts.most_common():
    print(f"{attack:<25} {count:>15,} ({count/total_rows*100:.4f}%)")

print("\nBINARY DISTRIBUTION")
for label, count in sorted(binary_counts.items()):
    print(f"Label {label}: {count:,}")

print(f"\nTOTAL ROWS: {total_rows:,}")

output = {
    "total_rows": total_rows,
    "attack_counts": dict(attack_counts),
    "binary_counts": dict(binary_counts)
}

import json
Path("iot_node/full_dataset_stats.json").write_text(
    json.dumps(output, indent=2)
)

print("\nStatistics saved to iot_node/full_dataset_stats.json")
print("ANALYSIS COMPLETE")
