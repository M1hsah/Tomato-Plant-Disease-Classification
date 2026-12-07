"""Validate saved metrics and plot seed-0 lab/field results for explanation."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


root = Path(__file__).resolve().parents[2]
results = pd.read_csv(root / "outputs/results.csv")
assert not results.duplicated(["run_name", "eval_set"]).any()
assert results["seed"].eq(0).all()
for row in results.itertuples(index=False):
    run = root / "outputs/runs" / row.run_name
    metrics = json.loads((run / "metrics.json").read_text())[row.eval_set]
    cm = pd.read_csv(run / f"confusion_{row.eval_set}.csv", index_col=0).to_numpy()
    denom = cm.sum(0) + cm.sum(1)
    class_f1 = np.divide(2 * np.diag(cm), denom, out=np.zeros(8), where=denom > 0)
    assert cm.sum() == row.n_images == metrics["n_images"]
    assert np.isclose(np.trace(cm) / cm.sum(), row.accuracy)
    assert np.isclose(class_f1.mean(), row.macro_f1)
    assert np.isclose(row.macro_f1, metrics["macro_f1"])

specs = [
    ("baseline", "majority", "none", "Majority baseline"),
    ("E1", "simple_cnn", "none", "Simple CNN - no aug"),
    ("E2", "simple_cnn", "standard", "Simple CNN - standard aug"),
    ("E3", "resnet18", "none", "ResNet18 - no aug"),
    ("E3", "resnet18", "standard", "ResNet18 - standard aug"),
]
fig, ax = plt.subplots(figsize=(10.5, 5.2))
y = np.arange(len(specs))
for eval_set, offset, color, label in [
    ("plantvillage_test", -0.17, "#2a78d6", "PlantVillage test (lab)"),
    ("plantdoc_field", 0.17, "#d86126", "PlantDoc field"),
]:
    rows = []
    for experiment, model, aug, _ in specs:
        selected = results[(results.experiment == experiment) & (results.model == model)
                           & (results.aug == aug) & (results.eval_set == eval_set)]
        assert len(selected) == 1
        rows.append(selected.iloc[0])
    values = np.array([row.macro_f1 for row in rows])
    lows = np.array([row.macro_f1_ci_low for row in rows])
    highs = np.array([row.macro_f1_ci_high for row in rows])
    ax.barh(y + offset, values, height=0.28, color=color, label=label,
            xerr=np.array([values - lows, highs - values]),
            error_kw={"elinewidth": 1, "capsize": 3, "ecolor": "#333333"}, zorder=3)
    for pos, value, high in zip(y + offset, values, highs):
        ax.text(max(value, high) + 0.012, pos, f"{value:.3f}", va="center", fontsize=10)
ax.set_yticks(y, [spec[3] for spec in specs], fontsize=11)
ax.invert_yaxis()
ax.set_xlim(0, 1.09)
ax.set_xticks(np.arange(0, 1.01, 0.2))
ax.set_xlabel("Macro-F1 (0 to 1; higher is better)", fontsize=11)
ax.set_title("Lab vs. field performance - seed 0", loc="left", fontsize=14, pad=42)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False, ncol=2, fontsize=10)
ax.grid(axis="x", color="#e6e6e6", linewidth=0.7, zorder=0)
ax.tick_params(axis="y", length=0)
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
fig.text(0.02, 0.025, "Lab n=1,508; field n=710. Error bars: 95% image-bootstrap CI (not across seeds).", fontsize=10)
fig.tight_layout(rect=(0, 0.065, 1, 1))
destination = root / "outputs/analysis"
fig.savefig(destination / "resnet18-results.png", dpi=180, facecolor="white")
plt.close(fig)

none = results[(results.model == "resnet18") & (results.aug == "none")
               & (results.eval_set == "plantdoc_field")].iloc[0]
aug = results[(results.model == "resnet18") & (results.aug == "standard")
              & (results.eval_set == "plantdoc_field")].iloc[0]
summary = {
    "validated_run_eval_pairs": len(results),
    "all_seeds": [0],
    "field_augmentation_delta_macro_f1": float(aug.macro_f1 - none.macro_f1),
    "field_augmentation_delta_accuracy_percentage_points": float((aug.accuracy - none.accuracy) * 100),
    "field_correct_predictions_none": round(none.accuracy * none.n_images),
    "field_correct_predictions_standard": round(aug.accuracy * aug.n_images),
    "resnet18_results": results[results.model == "resnet18"].to_dict(orient="records"),
}
(destination / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in summary.items() if k != "resnet18_results"}, indent=2))
print(destination / "resnet18-results.png")
