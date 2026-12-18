"""Reproduce the full-data validation and local-model selection experiment."""
import argparse
import os
from pathlib import Path

from run_pilot import run


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained", action="store_true", help="Reuse all three completed full strategy runs")
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUTF8="1")
    base = Path("federated_artifacts/full")
    out = base / "optimization"
    if (out / "test.json").exists():
        raise SystemExit("Archive the previous optimization folder before repeating this experiment.")
    if not args.trained:
        run("experiments/optimize_full")
    run("experiments/select_full")
    run("experiments/score_full")
    run("tools/verify_optimization")
    run("tools/diagnose_iot")
    run("tools/report_optimization")
    run("dashboard/build", "--config", str(base / "config.yaml"))
