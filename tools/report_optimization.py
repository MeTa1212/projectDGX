"""Generate a readable side-by-side full-data comparison from the frozen scores."""
import json
from pathlib import Path

base = Path("federated_artifacts/full/optimization")
scores = json.loads((base/"test.json").read_text())
choices = json.loads((base/"selected/decisions.json").read_text())
labels = {"bank":"Bank", "campus":"Campus", "iot":"IoT"}
arms = {"standalone":"Standalone", "fedavg":"FedAvg", "equal":"Equal weights", "fedprox":"FedProx",
        "fedavg_local":"FedAvg + local", "equal_local":"Equal weights + local", "fedprox_local":"FedProx + local",
        "selected":"Validation choice"}
lines = ["# Full-data model comparison", "", "## Validation decisions", "",
         "| Site | Model | Benign offset | Detection | False alarms | Macro-F1 |",
         "|---|---|---:|---:|---:|---:|"]
for node, label in labels.items():
    d = choices["nodes"][node]
    method, name = d["choice"]["source"].split("/")
    model = arms[method + ("_local" if name != "global.pt" else "")]
    m = d["validation"]
    lines.append(f'| {label} | {model} | {d["choice"]["offset"]:+.2f} | {m["attack_detection_rate"]:.2%} | {m["fpr"]:.2%} | {m["macro_f1"]:.2%} |')
lines += ["", "The choices above used only validation scores, with a 1% false-positive limit. A negative offset makes alerts more frequent. Each local model retains the last local training update before averaging. The validation choice includes the offset already applied in the saved checkpoint.", ""]
for node, label in labels.items():
    lines += [f"## {label} test results", "",
              "| Method | Attack detection | False alarms | Macro-F1 | Accuracy |",
              "|---|---:|---:|---:|---:|"]
    for key, name in arms.items():
        m = scores[node][key]
        lines.append(f'| {name} | {m["attack_detection_rate"]:.2%} | {m["fpr"]:.2%} | {m["macro_f1"]:.2%} | {m["accuracy"]:.2%} |')
    lines += ["", "| Class | Examples | FedAvg recall | Selected recall |", "|---|---:|---:|---:|"]
    for cls,count in m["per_class_support"].items():
        old = scores[node]["fedavg"]["per_class_recall"][cls]
        lines.append(f'| {cls} | {count:,} | {old:.2%} | {m["per_class_recall"][cls]:.2%} |')
    lines.append("")
lines += ["## Interpretation", "", "Attack detection counts any attack alert on a malicious flow. Class recall requires the correct attack category. False alarms are measured among benign flows. The test data was also used to report the earlier FedAvg baseline, so a fresh external holdout is needed to confirm these results."]
(base/"comparison.md").write_text("\n".join(lines), encoding="utf-8")
