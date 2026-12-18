"""Repeat the local training comparison on the prepared pilot splits."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

from run_pilot import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42, help="Training seed only")
    parser.add_argument("--cpu", action="store_true", help="Explicitly run on CPU")
    args = parser.parse_args()
    if args.rounds < 1 or args.seed < 0:
        parser.error("Use positive rounds and a nonnegative seed")
    root = Path(__file__).resolve().parent
    os.chdir(root)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUTF8="1")
    device = "cpu" if args.cpu else "cuda"
    env = root / (".venv" if args.cpu else ".venv-gpu")
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if python.is_file() and Path(sys.prefix) != env:
        sys.exit(subprocess.call([str(python), str(Path(__file__).resolve()), *sys.argv[1:]]))

    import yaml
    # Release the probe's CUDA context before starting all three Flower clients.
    if device == "cuda":
        probe = subprocess.run([sys.executable, "-c",
            "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; "
            "x=torch.ones((64,64),device='cuda'); (x@x).sum().item(); "
            "print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)"])
        if probe.returncode:
            sys.exit("CUDA check failed. See README.md for setup or use --cpu.")
    print("Training and evaluation device:", device, flush=True)
    cfg = yaml.safe_load(Path("pilot.yaml").read_text())
    for node in cfg["nodes"].values():
        for key in ("artifacts_dir", "global_dir", "processed_dir"):
            node[key] = str((root / node[key]).resolve())
        for split in ("train", "val", "test"):
            if not (Path(node["global_dir"]) / (split + ".npz")).is_file():
                sys.exit("Missing pilot arrays. Prepare the pilot with run_pilot.py first.")
    out = root / "federated_artifacts" / "laptop" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    cfg["seed"] = args.seed
    cfg["device"] = device
    cfg["federated"].update(rounds=args.rounds, server_address="127.0.0.1:8080")
    cfg["paths"]["shared_dir"] = "."
    cfg.pop("pilot_prune_collisions", None)
    path = out / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print("Output folder", out, flush=True)
    for step in ("tools/check_compatibility", "tools/check_splits", "experiments/run_standalone",
                 "experiments/run_flower_local", "experiments/evaluate_models", "experiments/compare_results"):
        run(step, "--config", str(path))
    result = json.loads((out / "results/eval_matrix.json").read_text())
    if result["global_round"] != args.rounds:
        raise RuntimeError("Unexpected final checkpoint")
    print("Comparison saved to", out / "results/comparison.md")


if __name__ == "__main__":
    main()
