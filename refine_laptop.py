"""Rebuild the local refinement experiment from the existing full FedAvg run."""
import os
from pathlib import Path
from run_pilot import run

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    os.environ.update(OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",PYTHONUTF8="1")
    base=Path("federated_artifacts/full")
    if (base/"refinement/test.json").exists():
        raise SystemExit("Archive the previous refinement folder before repeating.")
    for script in ["refine_data","train_refiners","refiner","calibrate_refiners","score_refiners"]:
        run("experiments/"+script)
    run("tools/verify_refinement")
    run("dashboard/build","--config",str(base/"config.yaml"))
