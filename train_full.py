"""Full-data laptop workflow. Run from the repository with CUDA-enabled Python."""
import argparse
import os
import sys
from pathlib import Path
from run_pilot import run


def main():
    os.chdir(Path(__file__).resolve().parent)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUTF8="1")
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="E:/projectDGX-full")
    p.add_argument("--prepared", action="store_true", help="Use existing full splits")
    args = p.parse_args()
    out = Path("federated_artifacts/full")
    if (out/"logs/run_summary.json").exists():
        sys.exit("Archive federated_artifacts/full first to preserve the previous run.")
    if not args.prepared:
        run("tools/scan_full", args.cache)
        run("tools/prepare_full", args.cache)
    run("tools/audit_full")
    for step in ("tools/check_full", "experiments/run_standalone", "experiments/run_flower_local",
                 "experiments/evaluate_models", "experiments/compare_results", "dashboard/build"):
        run(step, "--config", str(out/"config.yaml"))
    run("tools/verify_full")


if __name__ == "__main__":
    main()
