"""Compare the fixed official holdout before/after PD1; never tune on these scores."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


root = Path(__file__).resolve().parents[2]
out = root / "outputs/plantdoc_adaptation"
run = out / "runs/PD1_resnet18_aug-standard_cap-None_s0"
provenance = json.loads((out / "provenance.json").read_text())
cfg = yaml.safe_load((run / "config.yaml").read_text())
metrics = json.loads((run / "metrics.json").read_text())
before = provenance["initial_official_test_metrics"]
after = metrics["plantdoc_official_test"]
assert before["n_images"] == after["n_images"] == 68
assert cfg["train_source"] == "plantdoc" and cfg["n_train"] == 513 and cfg["n_val"] == 129
assert cfg["init_checkpoint_sha256"] == provenance["initial_checkpoint_sha256"]
assert cfg["init_checkpoint_epoch"] == 19
assert cfg["manifest_sha256"] == provenance["derived_manifest_sha256"]
assert "domain_gap" not in metrics and "plantdoc_field" not in metrics
assert hashlib.sha256((root / "data/manifest.csv").read_bytes()).hexdigest() == provenance["original_manifest_sha256"]
assert hashlib.sha256((root / "outputs/results.csv").read_bytes()).hexdigest() == provenance["previous_results_sha256"]
assert hashlib.sha256((root / cfg["init_checkpoint"]).read_bytes()).hexdigest() == provenance["initial_checkpoint_sha256"]
cm = pd.read_csv(run / "confusion_plantdoc_official_test.csv", index_col=0)
assert list(cm.columns) == cfg["labels"]
assert cm.to_numpy().sum() == 68
assert np.isclose(np.trace(cm.to_numpy()) / 68, after["accuracy"])
denom = cm.to_numpy().sum(0) + cm.to_numpy().sum(1)
class_f1 = np.divide(2 * np.diag(cm), denom, out=np.zeros(8), where=denom > 0)
assert np.isclose(class_f1.mean(), after["macro_f1"])
rows = []
for name, score in [("PV-trained starting checkpoint", before), ("PV -> PD adapted checkpoint", after)]:
    rows.append({"model": name, "accuracy": score["accuracy"], "macro_f1": score["macro_f1"],
                 "macro_f1_ci_low": score["macro_f1_ci_low"], "macro_f1_ci_high": score["macro_f1_ci_high"],
                 "correct_images": round(score["accuracy"] * 68), "n_images": 68})
table = pd.DataFrame(rows)
table.to_csv(out / "comparison.csv", index=False)
per_class = pd.DataFrame([
    {"label": label, "support": after["per_class"][label]["support"],
     "recall_before": before["per_class"][label]["recall"],
     "recall_after": after["per_class"][label]["recall"],
     "f1_before": before["per_class"][label]["f1-score"],
     "f1_after": after["per_class"][label]["f1-score"]}
    for label in cfg["labels"]])
per_class.to_csv(out / "per_class_comparison.csv", index=False)
history = pd.read_csv(run / "history.csv")
summary = {"n_test": 68, "epochs_completed": len(history), "best_epoch": cfg["best_epoch"],
           "best_val_macro_f1": cfg["best_val_macro_f1"], "train_time_s": cfg["train_time_s"],
           "accuracy_delta_percentage_points": (after["accuracy"] - before["accuracy"]) * 100,
           "macro_f1_delta": after["macro_f1"] - before["macro_f1"],
           "before": rows[0], "after": rows[1],
           "original_manifest_results_and_starting_weights_unchanged": True}
(out / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(table.to_string(index=False))
print(per_class.to_string(index=False))
print(json.dumps(summary, indent=2))
