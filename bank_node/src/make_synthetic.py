"""Generate a small fake NetFlow-style CSV to test the pipeline without the real dataset.

    python src/make_synthetic.py
Writes data/smoke/raw/synthetic_nf.csv (use with config_smoke.yaml).
The numbers are random; scores on this data mean nothing. It only checks the code runs.
"""
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "PROTOCOL", "L7_PROTO", "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS", "TCP_FLAGS",
    "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS", "FLOW_DURATION_MILLISECONDS", "DURATION_IN",
    "DURATION_OUT", "MIN_TTL", "MAX_TTL", "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT",
    "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN", "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES",
    "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS", "RETRANSMITTED_OUT_BYTES",
    "RETRANSMITTED_OUT_PKTS", "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT",
    "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES", "NUM_PKTS_256_TO_512_BYTES",
    "NUM_PKTS_512_TO_1024_BYTES", "NUM_PKTS_1024_TO_1514_BYTES", "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT", "ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_ID", "DNS_QUERY_TYPE",
    "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE", "SRC_TO_DST_IAT_MIN", "SRC_TO_DST_IAT_MAX",
    "SRC_TO_DST_IAT_AVG", "SRC_TO_DST_IAT_STDDEV",
]
assert len(FEATURES) == 43

CLASSES = {  # UNSW-NB15 style label names, name: share of rows
    "Benign": 0.80, "Exploits": 0.05, "Fuzzers": 0.03, "Generic": 0.03,
    "Reconnaissance": 0.03, "DoS": 0.02, "Backdoor": 0.02, "Analysis": 0.01,
    "Shellcode": 0.005, "Worms": 0.005,
}


def main(n=60000, seed=0, out="data/smoke/raw/synthetic_nf.csv"):
    rng = np.random.default_rng(seed)
    names = list(CLASSES)
    labels = rng.choice(names, size=n, p=list(CLASSES.values()))
    centers = {c: rng.normal(4, 1.5, len(FEATURES)) for c in names}
    centers["Benign"] = rng.normal(3, 1.5, len(FEATURES))

    X = np.empty((n, len(FEATURES)), dtype="float64")
    for c in names:
        idx = labels == c
        X[idx] = np.exp(rng.normal(centers[c], 1.6, size=(idx.sum(), len(FEATURES))))
    df = pd.DataFrame(X, columns=FEATURES)

    # dirty values to exercise the cleaning code
    df.iloc[::997, 5] = np.nan
    df.iloc[::1499, 9] = np.inf
    df = pd.concat([df, df.iloc[:200]], ignore_index=True)  # duplicates
    labels = np.concatenate([labels, labels[:200]])

    df.insert(0, "IPV4_SRC_ADDR", "10.0.0.1")
    df.insert(1, "L4_SRC_PORT", rng.integers(1024, 65535, len(df)))
    df.insert(2, "IPV4_DST_ADDR", "10.0.0.2")
    df.insert(3, "L4_DST_PORT", rng.choice([22, 80, 443], len(df)))
    df["Label"] = (labels != "Benign").astype(int)
    df["Attack"] = labels

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {out}: {len(df):,} rows, classes: {df['Attack'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
