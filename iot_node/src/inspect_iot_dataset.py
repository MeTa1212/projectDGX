import pandas as pd
from pathlib import Path

DATASET = Path("iot_node/data/raw/NF-ToN-IoT-v2.csv")

print("=" * 60)
print("IOT DATASET INSPECTION")
print("=" * 60)

if not DATASET.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET}")

# Read only the header
columns = pd.read_csv(DATASET, nrows=0).columns.tolist()

print(f"\nTotal columns: {len(columns)}")

print("\nCOLUMN NAMES:")
for i, col in enumerate(columns, 1):
    print(f"{i:02d}. {col}")

# Read a small sample
df = pd.read_csv(DATASET, nrows=10000, low_memory=False)

print("\nSAMPLE SHAPE:", df.shape)

print("\nDATA TYPES:")
print(df.dtypes.to_string())

print("\nMISSING VALUES:")
print(df.isnull().sum().to_string())

for col in ["Attack", "Label"]:
    if col in df.columns:
        print(f"\n{col} DISTRIBUTION (first 10,000 rows):")
        print(df[col].value_counts(dropna=False).to_string())

print("\n" + "=" * 60)
print("INSPECTION COMPLETE")
print("=" * 60)
