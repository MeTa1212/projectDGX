"""Canonical schema: ordered feature names and class list.

Every node must produce inputs in exactly this feature order and use exactly this class order.
The feature list is loaded from shared/feature_schema.json (copied from iot_node/iot_features.json).
If you ever change it, ALL nodes must be re-preprocessed and re-trained.
"""
import json
from pathlib import Path

UNIFIED_CLASSES = [
    "Benign",           # 0
    "DoS_DDoS",         # 1
    "Recon",            # 2
    "BruteForce",       # 3
    "Web",              # 4
    "Botnet",           # 5
    "Infiltration",     # 6
    "Exploit",          # 7
    "Backdoor",         # 8
    "MITM_Ransomware",  # 9
]
N_CLASSES = len(UNIFIED_CLASSES)
CLASS_INDEX = {c: i for i, c in enumerate(UNIFIED_CLASSES)}

FEATURES = json.loads(Path(__file__).with_name("feature_schema.json").read_text(encoding="utf-8"))
N_FEATURES = len(FEATURES)
