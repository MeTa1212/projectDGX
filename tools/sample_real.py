"""Uniform reservoir per raw attack label for the three supplied NetFlow CSVs."""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def sample(node, cap):
    rng = random.Random(42)
    base = Path(node + "_node")
    source, = (base / "data/raw").glob("NF-*.csv")
    out = base / "pilot"
    out.mkdir(exist_ok=True)
    counts, rows = Counter(), defaultdict(list)
    with source.open("rb") as f:
        header = next(f)
        assert header.rstrip().strip(b'"').endswith(b"Attack")
        # These exports have one record per line and no commas within Attack.
        for line in f:
            key = line.rsplit(b",", 1)[-1].strip().strip(b'"')
            counts[key] += 1
            bucket = rows[key]
            if len(bucket) < cap:
                bucket.append(line)
            else:
                j = rng.randrange(counts[key])
                if j < cap:
                    bucket[j] = line
    with (out / "flows.csv").open("wb") as f:
        f.write(header)
        for bucket in rows.values():
            for line in bucket:
                f.write(line.rstrip() + b"\n")
    stats = {k.decode(): [v, len(rows[k])] for k, v in counts.items()}
    (out / "sampling.json").write_text(json.dumps(stats, indent=2))
    print(node, sum(counts.values()), stats, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=6000)
    args = ap.parse_args()
    for name in ("bank", "campus", "iot"):
        sample(name, args.cap)
