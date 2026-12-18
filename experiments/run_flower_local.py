"""Start the Flower server and the three clients as four separate processes on this machine.

    python experiments/run_flower_local.py [--config federated_config.yaml] [--rounds N] [--port 8080]

This is the roadmap's "all clients as separate processes on one machine" setup. Logs go to
federated_artifacts/logs/{server,bank,campus,iot}.log. Works on Linux, macOS and Windows.
You can also run the four processes by hand in four terminals (see README).
"""
import argparse
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.config import NODES, load_config, sub_dir


def port_open(host, port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="federated_config.yaml")
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--timeout", type=int, default=3600, help="seconds before giving up")
    a = p.parse_args()
    cfg = load_config(a.config)
    host, port = cfg["federated"]["server_address"].rsplit(":", 1)
    port = a.port or int(port)
    if port_open(host, port):
        raise SystemExit("port already in use")
    address = f"{host}:{port}"
    log_dir = sub_dir(cfg, "logs")
    common = ["--config", str(Path(a.config).resolve() if Path(a.config).exists() else ROOT / a.config)]
    srv_cmd = [sys.executable, str(ROOT / "federated_server" / "server.py"), *common, "--server-address", address]
    if a.rounds:
        srv_cmd += ["--rounds", str(a.rounds)]

    procs, files = {}, []
    try:
        f = open(log_dir / "server.log", "w"); files.append(f)
        procs["server"] = subprocess.Popen(srv_cmd, stdout=f, stderr=subprocess.STDOUT)
        t0 = time.time()
        while not port_open(host, port):
            if procs["server"].poll() is not None:
                raise SystemExit("server exited early; see " + str(log_dir / "server.log"))
            if time.time() - t0 > 60:
                raise SystemExit("server did not open its port within 60s")
            time.sleep(0.5)
        for node in NODES:
            f = open(log_dir / f"{node}.log", "w"); files.append(f)
            cmd = [sys.executable, str(ROOT / "federated_clients" / f"{node}_client.py"), *common,
                   "--server-address", address]
            procs[node] = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        deadline = time.time() + a.timeout
        while any(pr.poll() is None for pr in procs.values()):
            if any(pr.poll() not in (None, 0) for pr in procs.values()):
                raise SystemExit(f"Flower process failed, see {log_dir}")
            if time.time() > deadline:
                raise SystemExit("timed out")
            time.sleep(1)
    finally:
        for pr in procs.values():
            if pr.poll() is None:
                pr.terminate()
        for f in files:
            f.close()
    codes = {k: pr.returncode for k, pr in procs.items()}
    print("exit codes:", codes)
    if any(c != 0 for c in codes.values()):
        for k in procs:
            print(f"--- last lines of {k}.log ---")
            print("".join(open(log_dir / f"{k}.log", errors="replace").readlines()[-12:]))
        sys.exit(1)
    print(f"all processes finished cleanly. Logs: {log_dir}")


if __name__ == "__main__":
    main()
