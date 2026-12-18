"""Reproduce the sampled local experiments from the project root."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def run(script, *args):
    print("Running", script, flush=True)
    subprocess.run([sys.executable, script + ".py", *args], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-samples", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ["PYTHONUTF8"] = "1"
    if Path("federated_artifacts/pilot/logs/run_summary.json").exists():
        raise SystemExit("Archive existing federated_artifacts/pilot before a new run")
    if not args.reuse_samples:
        run("tools/sample_real")
    run("tools/prepare_pilot")
    config = ["--config", "pilot.yaml"]
    for step in ("tools/check_compatibility", "tools/make_global_scaler", "tools/check_splits",
                 "experiments/run_standalone", "experiments/run_flower_local",
                 "experiments/evaluate_models", "experiments/compare_results",
                 "tools/provision"):
        run(step, *config)
    run("experiments/run_flower_local", "--config", "protected.yaml")
    run("experiments/research", *config)
    run("dashboard/build", *config)
    run("tools/verify_pilot")
