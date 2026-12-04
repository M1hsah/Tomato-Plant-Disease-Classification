# Tomato-Plant-Disease-Classification

CS/SE 4AL3 Group 12. Does a CNN trained on lab images (PlantVillage) generalize to
real-world field images (PlantDoc)?

All commands below are run from the project's root folder (the one containing this README).

## Shared trained models and results

The published seed-0 snapshot includes three ResNet18 checkpoints, the original
Simple CNN/majority baselines, complete formal-run results and both fixed
manifests. There is no need to retrain to inspect the results or load a model.
The snapshot is about 138 MiB and uses ordinary Git files, not Git LFS pointers.

While PRs #2/#3 are pending, clone the branch containing the complete snapshot:

```bash
git clone --branch feat/resnet18-plantdoc-adaptation https://github.com/M1hsah/Tomato-Plant-Disease-Classification.git
cd Tomato-Plant-Disease-Classification
python -m src.verify_artifacts
```

The verifier uses only Python's standard library and checks every shared file
against the sizes and SHA256 hashes in `artifacts.json`. Install the dependencies
in section 1 before loading models or opening the results notebook.

| Saved model | Checkpoint |
|---|---|
| ResNet18, PlantVillage, no augmentation | [E3 no augmentation](outputs/checkpoints/E3_resnet18_aug-none_cap-250_s0.pt) |
| ResNet18, PlantVillage, standard augmentation | [E3 standard augmentation](outputs/checkpoints/E3_resnet18_aug-standard_cap-250_s0.pt) |
| ResNet18, PlantVillage then PlantDoc | [PD1 adapted model](outputs/plantdoc_adaptation/checkpoints/PD1_resnet18_aug-standard_cap-None_s0.pt) |
| Simple CNN, no augmentation | [E1](outputs/checkpoints/E1_simple_cnn_aug-none_cap-250_s0.pt) |
| Simple CNN, standard augmentation | [E2](outputs/checkpoints/E2_simple_cnn_aug-standard_cap-250_s0.pt) |
| Majority baseline | [Majority](outputs/checkpoints/baseline_majority_aug-none_cap-None_s0.pt) |

For each formal run, its `config.yaml`, `history.csv`, `metrics.json`, per-class
reports and confusion matrices are included in the corresponding `outputs/runs/`
or `outputs/plantdoc_adaptation/runs/` directory. Aggregate result tables,
ResNet18 training logs, before/after and per-class comparisons, provenance and
analysis plots are also shared. Debug runs and publishing scratch files stay
local. The original and derived manifests are included with their exact bytes,
so recorded hashes work on Windows, macOS and Linux. Saved configuration paths
are repository-relative and use forward slashes.

To predict a single image on CPU using the adapted model, replace `leaf.jpg`
with your own image and run the following after installing dependencies:

```python
import torch
from PIL import Image
from src.prepare import LABELS
from src.train import build_model, get_transform

model = build_model("resnet18", pretrained=False)
checkpoint = torch.load(
    "outputs/plantdoc_adaptation/checkpoints/PD1_resnet18_aug-standard_cap-None_s0.pt",
    map_location="cpu", weights_only=True,
)
model.load_state_dict(checkpoint["model"])
model.eval()
with Image.open("leaf.jpg") as image:
    x = get_transform("none", train=False)(image.convert("RGB")).unsqueeze(0)
with torch.inference_mode():
    probabilities = model(x).softmax(dim=1)[0]
index = int(probabilities.argmax())
print(LABELS[index], float(probabilities[index]))
```

The PD1 checkpoint is standalone for prediction: its original E3 checkpoint is
not needed at inference time. Viewing existing results or predicting your own
image requires no dataset download. Re-evaluating all test images requires the
original image datasets under `data/raw/` (section 2); use the included manifests
instead of regenerating them. Use fresh experiment names/output directories for
new training runs to preserve these published snapshots.

## 1. Set up the environment (conda)

Requires [conda](https://docs.conda.io/) (Miniconda or Anaconda) and `git`.

```bash
conda create -n tomato python=3.11 -y
conda activate tomato
pip install -r requirements.txt
```

Run `conda activate tomato` again every time you open a new terminal.

Check that PyTorch can see your GPU (training also works on CPU, just much more slowly):

```bash
python -c "import torch; print('GPU available:', torch.cuda.is_available())"
```

If this prints `False` on a machine with an NVIDIA GPU, reinstall PyTorch using the
command for your system from https://pytorch.org/get-started/locally/ (choose *Pip*),
inside the activated `tomato` environment.

To use the environment in Jupyter or VS Code notebooks, register it once:

```bash
python -m ipykernel install --user --name tomato --display-name "Python (tomato)"
```

**Using WSL?** Keep the project inside the Linux file system (e.g. under `~`), not under
`/mnt/c/...`. Reading thousands of images from the Windows drive is many times slower.

## 2. Download the data

Only tomato images are kept for training/evaluation. PlantVillage uses sparse
checkout; the PlantDoc helper also caches its full upstream ZIP (about 939 MiB),
so allow a few GB of local disk space. Raw images and download caches are
gitignored; only the selected fixed manifests and formal model/result snapshots
are tracked. New/debug runs and other generated files remain ignored by default.

```bash
python -c "from pathlib import Path; Path('data/raw').mkdir(parents=True, exist_ok=True)"
git clone --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset.git data/raw/plantvillage
git -C data/raw/plantvillage sparse-checkout set --no-cone '/raw/color/Tomato___*' '/leaf_grouping/filtered_leafmaps/Tomato___*'

python -m src.download_plantdoc
```

The PlantDoc helper downloads the official ZIP archive, caches it under
`data/raw/.downloads/`, and extracts only tomato images. Some original filenames
contain `?`, which Windows cannot store. The helper encodes invalid characters
(for example `?` becomes `%3F`); the image loader resolves these aliases while
keeping the original manifest's paths, labels, groups and splits unchanged.
It refuses to overwrite images with different contents or extract filename
collisions. Use `--ref <commit>` to pin an upstream revision, or
`--archive <file.zip>` to extract an existing archive offline.

Dataset sources: [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset)
(Hughes & Salathé, 2015) and [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset)
(Singh et al., 2020).

## 3. Build the manifest (once)

The shared snapshot already includes the original Simple CNN manifest at
`data/manifest.csv` and the derived PlantDoc manifest. Skip preparation when
using these experiments. The original manifest works with the portable PlantDoc
filenames above. Only create a new manifest when no existing experimental split
needs to be preserved:

```bash
python -m src.prepare --data-dir data/raw --out data/manifest.csv
```

This checks image counts, groups PlantVillage photos by leaf, deduplicates
PlantDoc, and writes the fixed train/val/test split to `data/manifest.csv`.
It also writes `reports/dedup_report.csv` and `reports/dedup_pairs.png`
(a contact sheet of flagged near-duplicates to spot-check).

Expected split: PlantVillage 12,064 train / 1,508 val / 1,508 test; PlantDoc 710 field test images.

**Do not regenerate the manifest after experiments start** — the split must stay fixed.

## 4. Train and evaluate

```bash
python -m src.train --config configs/E1.yaml --overfit    # sanity check: should reach ~100% on 32 images
python -m src.train --config configs/E1.yaml --debug      # tiny subset, 1 epoch: checks everything runs

python -m src.train --config configs/baseline_majority.yaml   # majority-vote baseline (about 1 minute)
python -m src.train --config configs/E1.yaml --seed 0     # simple CNN, original images
python -m src.train --config configs/E2.yaml --seed 0     # simple CNN, with data augmentation
python -m src.train --evaluate outputs/runs/<run_name>    # re-evaluate a saved run without retraining
```

Omit `--seed` to run every seed listed in the config. If training crashes with an
out-of-memory error, lower `batch_size` in the config; if data loading hangs, set `num_workers: 0`.

E1-E3 training uses PlantVillage only; the best epoch is picked on PlantVillage val.
Each run is then evaluated on PlantVillage test and on the PlantDoc field images.
Results go to `outputs/results.csv` (one row per run and eval set) and
`outputs/runs/<run_name>/` (config, training history, metrics, confusion matrices).

### ResNet18 fine-tuning (E3)

ResNet18 uses ImageNet-pretrained weights and an 8-class head (11,180,616 total
parameters). Its model construction and two-stage training live in
`src/resnet18.py`. `src/training.py` holds the shared epoch, prediction, loss and
macro-F1 functions; `src/train.py` remains the CLI, data-loading and evaluation
entry point for all models. ResNet18 uses the same manifest, class order,
preprocessing and evaluation code as Simple CNN.

```bash
python -m src.train --config configs/E3_resnet18_none.yaml --debug
python -m src.train --config configs/E3_resnet18_none.yaml --overfit

python -m src.train --config configs/E3_resnet18_none.yaml --seed 0
python -m src.train --config configs/E3_resnet18_standard.yaml --seed 0

python -m src.train --evaluate outputs/runs/E3_resnet18_aug-none_cap-250_s0
```

Both configs default to seed 0 and a cap of 250 training images per class, sampled
with the same whole-leaf-group rule as E1/E2. Add seeds to `seeds` and omit `--seed`
to run several seeds. The two configs differ only in training augmentation.

- Epochs 1-3: train only the new head at `lr: 0.001`; freeze the backbone's
  parameters and BatchNorm running statistics.
- Epochs 4-20: unfreeze all layers; use `backbone_lr: 0.0001` for the backbone
  and `lr: 0.001` for the head, with cosine decay over the remaining epochs.
  The head's AdamW optimizer state is retained at the transition.
- Select the best checkpoint across both stages using PlantVillage validation
  macro-F1. Early stopping starts after unfreezing, with patience 4. PlantDoc
  is never used for fine-tuning, early stopping or model selection.

`epochs` includes `warmup_epochs`. A debug run is just one head-only epoch; it
writes diagnostic files under `debug_...` but never adds rows to `results.csv`.
`--overfit` is a separate sanity check: it trains all layers on the same fixed
32-image batch and does not run the two-stage schedule. Neither check measures
generalization. `history.csv` records the stage, head LR and backbone LR (zero
while frozen), along with the existing training/validation columns.

The first training/overfit run downloads about 45 MB of ImageNet weights into
torchvision's cache; a failed download raises an error instead of silently
training from scratch. Re-evaluating a saved checkpoint needs no weight download.
For offline smoke tests only, a separate config can set `pretrained: false`;
keep `pretrained: true` for the actual E3 experiments.

Local CUDA training is supported (including an RTX 4060 with 8 GB); mixed
precision is enabled automatically on CUDA. Start with batch size 32 and reduce
it to 16 if other GPU workloads leave too little memory. On Windows, use
`num_workers: 0` if worker processes stall. CPU/MPS are also supported.

After training, each run is evaluated on PlantVillage test, all deduplicated
PlantDoc field images, and the PlantDoc official test subset. The existing
`results.ipynb` picks up these runs without a separate ResNet18 evaluation step.
Comparisons with E1/E2 measure the pretrained fine-tuning approach as well as
the architecture, since Simple CNN was trained from scratch.

### PlantDoc adaptation (PD1)

PD1 continues the best E3 standard-augmentation checkpoint on field images. It
uses a separate manifest and output directory, preserving the original lab-to-field
experiments. The shared snapshot includes both manifests and the E3/PD1 weights.
Download the images to re-evaluate; to reproduce training with separate output
names, the commands are:

```bash
python -m src.prepare_plantdoc
python -m src.train --config configs/PD1_resnet18_plantdoc.yaml --debug
python -m src.train --config configs/PD1_resnet18_plantdoc.yaml --seed 0
python -m src.train --evaluate outputs/plantdoc_adaptation/runs/PD1_resnet18_aug-standard_cap-None_s0
```

Preparation reads `data/manifest.csv` and writes `data/manifest_plantdoc.csv`.
After deduplication, the 68 original official test images stay test-only. The
642 original training images are sorted by path and stratified with split seed
42 into 513 train / 129 val. Labels, paths, group IDs, duplicate exclusions and
PlantVillage rows remain unchanged. Existing different manifests are never
overwritten; experiments must keep their derived split fixed too.

The config adds `train_source: plantdoc`, `init_checkpoint`, and
`eval_sets: [plantdoc_official_test]`. A supplied checkpoint takes precedence
over ImageNet initialization, and its eight-class head is loaded intact. New
AdamW state is created; all layers train immediately (`warmup_epochs: 0`) with
head LR 1e-4, backbone LR 1e-5, cosine decay, batch size 16, up to 20 epochs and
patience 4. `cap: null` keeps all field training images and applies class weights
computed only from those training labels. Selection uses PlantDoc val macro-F1.

The original 710-image field pool now contains training/validation images, so
PD1 refuses to evaluate that pool or compute its old lab-to-field domain gap.
Metrics, reports and confusion matrices use only the same 68 official test
images as before. The starting E3 checkpoint scored 38.24% accuracy and 0.301
macro-F1 on those images; compare against these scores, not against the earlier
710-image field scores.

Results are under `outputs/plantdoc_adaptation/`, including a separate
`results.csv`. The original notebook continues to display `outputs/` runs;
PD1 is intentionally separate because its training and evaluation protocol
differs. Run configs record the manifest and initialization-checkpoint hashes,
source epoch, labels and train/val sizes. Saved-run evaluation needs only its
own checkpoint and unchanged manifest, not the original initialization file.
The default configuration for E1-E3 and their saved runs remains compatible.

The local seed-0 PD1 run stopped after 18 epochs and selected epoch 14 on PD val
macro-F1 (0.440). On the fixed 68-image official test, accuracy increased from
38.24% (26 correct) to 52.94% (36 correct), and macro-F1 from 0.301 to 0.531
(95% image-bootstrap CI: [0.404, 0.637] for the adapted model). Training took
526 seconds on the RTX 4060 Laptop GPU. This is one seed and a small test set;
it is not comparable to the original 710-image field score. Shared before/after
and per-class tables are saved as `comparison.csv` and
`per_class_comparison.csv` under the adaptation output directory.

### Code checks (no dataset or network required)

```bash
python -m unittest discover -s tests -v
```

These checks use synthetic images and randomly initialized ResNet18 weights to
verify stage switching, checkpoint loading, shared evaluation and baseline
compatibility. They do not establish classification accuracy on real leaves.

## 5. View results

Open `results.ipynb` (kernel: *Python (tomato)*) and *Run All*. It only reads `outputs/`
(no training), and shows the dataset split, a results table, the lab-vs-field drop, charts,
per-class recall, confusion matrices and model cost. Charts are also saved to
`reports/figures/` for the report.
