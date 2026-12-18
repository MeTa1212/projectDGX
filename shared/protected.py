"""Three-party demonstration with a trusted offline mask dealer. No dropout recovery."""
import hashlib
import hmac
import json
import os

import numpy as np

from shared.config import NODES

SCALE = 2**24


def directory(cfg):
    return cfg["_root"] / cfg["private_dir"]


def provision(folder, shapes, rounds):
    """Independent additive one-time masks summing to zero modulo 2**64."""
    server = folder / "server"
    server.mkdir(parents=True)
    for n in NODES:
        (folder / n).mkdir()
        key = os.urandom(32)
        (folder / n / "auth.key").write_bytes(key)
        (server / (n + ".key")).write_bytes(key)
    for r in range(1, rounds + 1):
        remaining = [np.zeros(s, dtype="<u8") for s in shapes]
        for n in NODES:
            if n == NODES[-1]:
                pads = remaining
            else:
                pads = [np.frombuffer(os.urandom(a.nbytes), "<u8").reshape(a.shape) for a in remaining]
                for a, b in zip(remaining, pads):
                    a -= b
            np.savez(folder / n / f"{r}.npz", *pads)


def mask(folder, node, r, arrays, count):
    path = folder / node / f"{r}.npz"
    with path.open("rb") as f, np.load(f) as z:
        pads = [z[k] for k in z.files]
    path.unlink()  # fail closed on a repeated round
    out = []
    for x, pad in zip(arrays, pads, strict=True):
        q = np.rint(x.astype(float) * count * SCALE)
        if not np.isfinite(q).all() or np.abs(q).max() >= 2**60 or x.shape != pad.shape:
            raise ValueError("unsafe fixed point encoding")
        out.append(q.astype("<i8").view("<u8") + pad)
    return out


def combine(groups, total):
    if len(groups) != len(NODES) or total <= 0:
        raise ValueError("all clients required")
    result = []
    for layer in zip(*groups, strict=True):
        if any(a.dtype != np.uint64 or a.shape != layer[0].shape for a in layer):
            raise ValueError("bad mask format")
        summed = np.sum(layer, axis=0, dtype=np.uint64).view(np.int64)
        result.append((summed.astype(float) / (total * SCALE)).astype("float32"))
    return result


def tag(key, kind, r, count, metrics, arrays=(), loss=None):
    header = json.dumps([kind, r, count, metrics, loss], sort_keys=True, allow_nan=False)
    mac = hmac.new(key, header.encode(), hashlib.sha256)
    for x in arrays:
        mac.update(str((x.shape, x.dtype.str)).encode())
        mac.update(x.tobytes())
    return mac.digest()


def authenticate(folder, kind, r, replies):
    if sorted(x[1]["node"] for x in replies) != sorted(NODES):
        raise ValueError("expected each client exactly once")
    for count, data, arrays, loss in replies:
        metrics = data.copy()
        actual = metrics.pop("tag")
        key = (folder / "server" / (data["node"] + ".key")).read_bytes()
        expected = tag(key, kind, r, count, metrics, arrays, loss)
        if count <= 0 or not hmac.compare_digest(actual, expected):
            raise ValueError("client authentication failed")
