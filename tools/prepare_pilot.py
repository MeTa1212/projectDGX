"""Build independent pilot artifacts without modifying existing node outputs."""
from pathlib import Path
import os
import json
import subprocess
import sys
import yaml


def prepare():
    cfg = yaml.safe_load(Path("federated_config.yaml").read_text())
    cfg["pilot_prune_collisions"] = True
    cfg["paths"]["shared_dir"] = "federated_artifacts/pilot"
    cfg["federated"].update(batch_size=1024, rounds=10)
    for node, dirs in cfg["nodes"].items():
        base = Path(node + "_node/pilot")
        local = yaml.safe_load(Path("bank_node/config.yaml").read_text())
        for key, name in zip(("processed_dir", "artifacts_dir", "global_dir"),
                             ("processed", "artifacts", "global")):
            dirs[key] = str((base / name).as_posix())
        local["paths"].update(raw_csv=(base / "flows.csv").as_posix(),
                              processed_dir=dirs["processed_dir"], artifacts_dir=dirs["artifacts_dir"])
        local["data"]["group_features"] = True
        local["train"].update(epochs=3, batch_size=1024)
        path = base / "config.yaml"
        path.write_text(yaml.safe_dump(local))
        # Use one numeric conversion, duplicate removal and signed-log policy for all sites.
        for script in ("bank_node/src/preprocess.py", node + "_node/src/train.py"):
            subprocess.run([sys.executable, script, "--config", str(path)], check=True)
            stats = json.loads((base / "artifacts/preprocess_stats.json").read_text())
            if stats["unmapped_labels"]:
                raise ValueError(stats["unmapped_labels"])
    Path("pilot.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    prepare()
