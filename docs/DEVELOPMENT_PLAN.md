# Development Plan: Tomato Disease Classification (Lab → Field)

**Version:** 0.6
**Last updated:** 2026-12-04
**Course:** CS/SE 4AL3, McMaster University, Fall 2026, Group 12
**Team:** Hashim Butt, Alex Liu, Zuning Wang

This is the team's working plan: what we are building, how, and what is out of scope.
When the plan changes, update the relevant section and bump the version (see [Versioning](#versioning)).

---

## 1. Project summary

Single-label, multi-class image classification of tomato leaf diseases.

**Research question:** Does a CNN trained on lab-controlled PlantVillage images generalize to real-world PlantDoc field images, and do data augmentation and a stronger (pretrained) architecture help?

**Design (from the proposal, agreed with TA Abdelaziz Serour):**
1. Train on original PlantVillage images.
2. Train again with data augmentation and compare.
3. Compare a simple CNN against ResNet18 and EfficientNet-B0 (performance and computational cost).
4. Evaluate the models on **unseen PlantDoc field images**.

For the original E1-E3 lab-to-field experiments, PlantDoc is **test-only**.
The separate PD1 adaptation experiment below uses only PlantDoc's original
training pool for fitting/validation; the deduplicated official test remains
held out from fitting, model selection and hyperparameter tuning.

Proposal success target: 80–85% accuracy (on PlantVillage). PlantDoc scores are expected to be much lower; measuring that drop is the point.

## 2. Scope

**Progress report (due Nov 10):** focus on PlantVillage.
- Majority-vote baseline
- Simple CNN on original PlantVillage images
- Simple CNN with standard augmentation
- PlantDoc numbers are computed automatically, but the report can treat PlantDoc evaluation as "next steps"

**Final project:**
- ResNet18 and EfficientNet-B0, each with and without augmentation
- Small PlantVillage cap comparison (100, 250, uncapped) with the best model
- All models evaluated on PlantDoc; a few plots for the write-up
- PD1: adapt the existing PV-trained ResNet18 to PlantDoc with a separate fixed train/val split and official-test evaluation

**Out of scope:** Grad-CAM, the `strong` augmentation preset (exists in code, unused), segmented PlantVillage images, FLOPs counting, calibration, large cap sweeps. Running 3 seeds per configuration is optional (only if time allows); 1 seed is the default.

## 3. Classes (8)

The proposal says 9 classes, but its image total (15,824) is the 8-class count. Spider mites is excluded (PlantDoc has only 2 images). Target spot is excluded (no PlantDoc images). Reports should say 8 classes and explain why.

| Canonical label | PlantVillage folder (`raw/color/`) | PlantDoc folder (`train/`, `test/`) |
|---|---|---|
| `bacterial_spot` | `Tomato___Bacterial_spot` | `Tomato leaf bacterial spot` |
| `early_blight` | `Tomato___Early_blight` | `Tomato Early blight leaf` |
| `late_blight` | `Tomato___Late_blight` | `Tomato leaf late blight` |
| `leaf_mold` | `Tomato___Leaf_Mold` | `Tomato mold leaf` |
| `septoria_leaf_spot` | `Tomato___Septoria_leaf_spot` | `Tomato Septoria leaf spot` |
| `mosaic_virus` | `Tomato___Tomato_mosaic_virus` | `Tomato leaf mosaic virus` |
| `yellow_leaf_curl_virus` | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | `Tomato leaf yellow virus` |
| `healthy` | `Tomato___healthy` | `Tomato leaf` |

The mapping lives in `CLASSES` in `src/prepare.py`; import it everywhere. Label index = row order above. Do not reorder. Folder names contain spaces; always quote paths.

## 4. Data

- **PlantVillage:** https://github.com/spMohanty/PlantVillage-Dataset (Hughes & Salathé 2015, arXiv:1511.08060). Lab photos of single leaves on plain backgrounds, labeled by plant pathologists. Use `raw/color/` only.
- **PlantDoc:** https://github.com/pratikkayal/PlantDoc-Dataset (Singh et al. 2020, arXiv:1911.10317). Field photos scraped from the web; some label noise; image sizes vary widely.

Download commands are in the README (PlantVillage sparse checkout and a portable
PlantDoc archive helper). `data/` is gitignored; the datasets are far over 50 MB,
so the submission links to them. Raw images remain local. The curated seed-0
manifests, formal checkpoints and complete result snapshots are now explicitly
shared in the repository; new/debug runs remain ignored.

Counts (before dedup): PlantVillage 15,080; PlantDoc 675 train + 69 test = 744. `prepare.py` checks these and fails loudly if they differ.

### Manifest (`data/manifest.csv`, built once by `python -m src.prepare`)
Columns: `path, source, label, label_idx, orig_split, group_id, phash, is_duplicate, split, width, height`.

- **Leaf grouping:** PlantVillage has several photos of the same leaf (typically 4, from different angles). The dataset's leaf maps (`leaf_grouping/filtered_leafmaps/`) give leaf IDs for about 9,700 images; the rest fall back to perceptual-hash grouping (mostly one image per group). Limitation worth stating in reports: images without a leaf map could still have a sibling photo in another split.
- **Dedup (phash, Hamming ≤ 5):** PlantDoc near-duplicates keep one copy; if copies have different labels, all are dropped (label noise). PlantDoc images matching a PlantVillage image would be dropped (none found). Report: `reports/dedup_report.csv`, `reports/dedup_pairs.png`.
- **Result:** PlantVillage 12,064 train / 1,508 val / 1,508 test; PlantDoc field test 710 images (official `test/` subset: 68 of 69).

## 5. Splits

- **PlantVillage:** group-aware stratified 80/10/10 (`StratifiedGroupKFold`, seed 42). No leaf in more than one split.
- **PlantDoc:** all non-duplicate images = field test set. Also report the official `test/` subset for comparability.
- **Model selection** (early stopping, epochs, hyperparameters) uses PlantVillage val only.
- **Never regenerate the manifest** after experiments start. If the split must change, rerun everything. When working on another machine, copy `data/manifest.csv` rather than rebuilding it, so the split is guaranteed identical.

PD1 is a separate adaptation protocol: derive `data/manifest_plantdoc.csv` from
the original manifest without editing it. Keep all 68 deduplicated official test
images, sort the original 642-image training pool by path, and stratify with
seed 42 into 513 train / 129 val. Change only the kept PlantDoc split values;
all other metadata and PlantVillage rows remain intact. Check all eight classes
and path/group/phash disjointness. Model selection uses only PlantDoc val.
The old 710-image field pool must not be evaluated after training on its members.

## 6. Capping PlantVillage

Per-class cap on the PlantVillage **training** split only (val/test fixed), sampling whole leaf groups. Default **250 per class**. Final cap comparison: 100, 250, None (uncapped). When uncapped, use class-weighted cross-entropy (yellow leaf curl is ~35% of PlantVillage).

## 7. Preprocessing and augmentation

RGB, ImageNet mean/std normalization. Images on disk are never modified; all transforms run on the fly when an image is loaded.
- **Eval / `aug: none`:** resize shorter side to 256, center crop 224.
- **`aug: standard`:** RandomResizedCrop(224, scale 0.6–1.0), horizontal + vertical flip, rotation ±30°, ColorJitter(0.3, 0.3, 0.3, 0.05). Training images only.

## 8. Models

| Name | Details |
|---|---|
| `majority` | Majority-vote baseline: always predicts the most common training class (fit on uncapped train) |
| `simple_cnn` | From scratch: 4 conv blocks (conv3×3 → BN → ReLU → maxpool; 32, 64, 128, 256 channels), global average pool, dropout 0.3, linear to 8 |
| `resnet18` | torchvision, `ResNet18_Weights.IMAGENET1K_V1`, replace `fc`; implemented in `src/resnet18.py` |
| `efficientnet_b0` | torchvision, `EfficientNet_B0_Weights.IMAGENET1K_V1`, replace classifier (final project) |

Pretrained models: train the new head for 2–3 epochs with the backbone frozen, then unfreeze with a lower backbone LR. Log parameter count and inference time per image (computational cost comparison from the proposal).

ResNet18 now has two E3 configs (no augmentation / standard augmentation), each
defaulting to seed 0. Its 20-epoch budget includes 3 head-only epochs with frozen
backbone parameters and BatchNorm statistics. The head LR is 1e-3; after
unfreezing, the backbone LR is 1e-4 and both groups use cosine decay. The same
optimizer retains the head's AdamW state. Early stopping starts after unfreezing
with a fresh patience window of 4; the best checkpoint is selected across both
stages using PlantVillage val macro-F1. Short debug runs may end during warm-up.
Both seed-0 experiments have been trained and evaluated on the existing Simple
CNN manifest. Their results are recorded below; generated outputs and weights
are included in the curated shared snapshot described below.

## 9. Training

- Loss: cross-entropy. Optimizer: AdamW, weight decay 1e-4. LR 1e-3 (head / simple CNN), 1e-4 backbone after unfreezing; cosine schedule
- Batch size 32, up to 20 epochs, early stopping on PlantVillage val macro-F1 (patience 4)
- Mixed precision on CUDA; must also run on CPU/MPS. Device detected automatically (local, WSL or Colab)
- `--overfit` (fit 32 images, sanity check) and `--debug` (tiny subset, 1 epoch) flags
- Checkpoints: `outputs/checkpoints/<run_name>.pt` (gitignored)

## 10. Evaluation

Every E1-E3 run is evaluated on PlantVillage test, PlantDoc field (all), and the PlantDoc official test subset.
- Accuracy, **macro-F1** (primary, since classes are imbalanced), weighted-F1, top-2 accuracy
- Per-class precision/recall/F1 (`classification_report`), confusion matrix (PNG + CSV)
- 95% bootstrap CI for macro-F1 (PlantDoc sets are small)
- Domain gap = PlantVillage-test macro-F1 − PlantDoc-field macro-F1 (the accuracy drop is shown in `results.ipynb`)
- One row per (run, eval set) appended to `outputs/results.csv`; per-run files in `outputs/runs/<run_name>/`
- `results.ipynb` collects everything into tables and charts, and saves figures to `reports/figures/`

PD1 reuses the same metrics, reports, matrices and bootstrap code but evaluates
only the official 68-image PlantDoc subset. It has no lab-to-field domain gap.
Use a separate `outputs/plantdoc_adaptation/` tree to avoid mixing protocols in
the original notebook and result table. Its starting checkpoint's official-test
scores are 0.382 accuracy / 0.301 macro-F1, not its 710-image field scores.

## 11. Experiments

Run name: `<experiment>_<model>_aug-<aug>_cap-<cap>_s<seed>`. One YAML per experiment in `configs/`.

| ID | Stage | Model | Aug | Cap | Config |
|---|---|---|---|---|---|
| baseline | Progress report | majority | none | None | `configs/baseline_majority.yaml` |
| E1 | Progress report | simple_cnn | none | 250 | `configs/E1.yaml` |
| E2 | Progress report | simple_cnn | standard | 250 | `configs/E2.yaml` |
| E3 | Final | resnet18 | none, standard | 250 | `configs/E3_resnet18_none.yaml`, `configs/E3_resnet18_standard.yaml` |
| E3 | Final | efficientnet_b0 | none, standard | 250 | to do |
| E4 | Final | best from E3 | best from E3 | 100, 250, None | to do |
| PD1 | Adaptation | PV-trained resnet18 | standard | None | `configs/PD1_resnet18_plantdoc.yaml` |

PD1 starts from the standard-augmentation E3 checkpoint (epoch 19, selected on
PV val). Preserve its head, create a fresh optimizer, and unfreeze immediately.
Use head LR 1e-4 / backbone LR 1e-5, cosine decay, batch size 16, weight decay
1e-4, up to 20 epochs and patience 4 on PD val macro-F1. Use all 513 training
images with class-weighted cross-entropy and training seed 0.

Plots (final): macro-F1 bar chart per configuration (PlantVillage vs PlantDoc side by side), cap curve, per-class recall.

## 12. Status

| Item | State |
|---|---|
| Data download, manifest, dedup, split | Done |
| Majority baseline | Done |
| E1 (seed 0) | Done |
| E2 (seed 0) | Done; original submission results imported for comparison |
| Results notebook | Done |
| E3 ResNet18 (seed 0) | Both augmentation settings trained and evaluated; 14 regression tests passed |
| E3 EfficientNet-B0, E4 | Not started (final project) |
| PD1 PlantDoc adaptation | Done (seed 0): 513/129/68 split verified, debug and formal training completed; all 20 regression tests passed |

Results so far (seed 0):

| Run | PlantVillage test acc / macro-F1 | PlantDoc field acc / macro-F1 | Domain gap (macro-F1) |
|---|---|---|---|
| Majority baseline | 0.355 / 0.065 | 0.101 / 0.023 | 0.042 |
| E1 simple CNN, no aug | 0.947 / 0.939 | 0.196 / 0.136 | 0.803 |
| E2 simple CNN, standard aug | 0.853 / 0.804 | 0.186 / 0.142 | 0.662 |
| E3 ResNet18, no aug | 0.985 / 0.978 | 0.345 / 0.242 | 0.736 |
| E3 ResNet18, standard aug | 0.984 / 0.980 | 0.342 / 0.256 | 0.724 |

E1/E2 numbers above come from the original progress-report submission. E3 used
the same manifest, seed 0 and whole-group cap of 250 (2,012 training images).
Training ran on an RTX 4060 Laptop GPU with batch size 32. The no-augmentation
run stopped after epoch 12, selected epoch 8, and took 998.2 seconds; standard
augmentation ran 20 epochs, selected epoch 19, and took 2,554.7 seconds.

ResNet18's pretrained fine-tuning approach improves field macro-F1 relative to
Simple CNN, but the lab-to-field gap remains large. Augmentation raises E3 field
macro-F1 from 0.242 to 0.256 while accuracy falls from 0.345 to 0.342. The field
macro-F1 95% image-bootstrap intervals overlap (no aug: [0.216, 0.267]; standard:
[0.227, 0.280]), and there is only one training seed. These results do not
establish a stable augmentation advantage or isolate architecture from pretraining.

PD1 evaluates a different protocol on the same official 68-image held-out subset:

| Checkpoint | Official test accuracy | Official test macro-F1 | Macro-F1 95% image-bootstrap CI |
|---|---|---|---|
| E3 standard-augmentation starting checkpoint | 0.382 (26/68) | 0.301 | [0.197, 0.395] |
| PD1 after PlantDoc adaptation | 0.529 (36/68) | 0.531 | [0.404, 0.637] |

PD1 stopped after epoch 18, selecting epoch 14 with PD val macro-F1 0.440.
Training took 526 seconds. On this fixed test set the adapted model correctly
classifies 10 more images (+14.71 accuracy percentage points). It is a single-seed
result on a small test set, not an evaluation on the former 710-image field pool.
Original manifest, result table and starting checkpoint hashes were verified
unchanged after training. Detailed shared tables are in
`outputs/plantdoc_adaptation/comparison.csv` and `per_class_comparison.csv`.

### Shared seed-0 artifact snapshot (2026-12-04)

Share all six formal checkpoints (three ResNet18 models plus E1/E2 and the
majority baseline), complete formal-run directories, result tables, available
ResNet18 logs, comparisons, analysis figures and the two fixed manifests.
The 87 artifact files total about 138 MiB. Each file's exact size and SHA256 are
recorded in `artifacts.json`; `python -m src.verify_artifacts` verifies a clone
without requiring PyTorch or raw image data. `.gitattributes` preserves snapshot
bytes across platforms, and shared run configurations use portable relative paths.
The README includes CPU prediction and result-viewing instructions. Raw images,
debug runs, download caches and publishing scratch files remain local.

## 13. Repository structure and commands

```
.
├── README.md         # setup (conda), data download, commands
├── requirements.txt
├── results.ipynb     # results tables and charts (reads outputs/, no training)
├── configs/          # one YAML per experiment
├── artifacts.json    # published checkpoint/result inventory and SHA256 checksums
├── data/             # shared fixed manifests; raw images/cache ignored
├── outputs/          # selected formal snapshots shared; other generated files ignored
├── reports/          # dedup report, figures/ for the write-up
├── docs/             # this plan, LaTeX reports (Progress Report/main.tex)
├── tests/            # offline synthetic-data regression checks
└── src/
    ├── data_paths.py # original/portable filename resolution; preserves the manifest
    ├── download_plantdoc.py # official ZIP downloader for Windows-compatible tomato images
    ├── prepare.py    # classes, manifest, counts check, leaf groups, phash, dedup, splits
    ├── prepare_plantdoc.py # derive/validate the separate fixed PlantDoc adaptation splits
    ├── verify_artifacts.py # verify the shared snapshot without ML dependencies
    ├── train.py      # CLI, dataset, simple models/trainer, shared final evaluation
    ├── training.py   # shared epoch, prediction, loss and macro-F1 functions
    └── resnet18.py   # ResNet18 model and two-stage fine-tuning
```

Keep model-specific ResNet18 training in its own module. Reuse the shared training
primitives and the existing evaluation pipeline; avoid duplicate evaluation
implementations and imports from model modules back into the CLI.

```bash
python -m src.prepare --data-dir data/raw --out data/manifest.csv
python -m src.train --config configs/E1.yaml [--seed 0] [--debug] [--overfit]   # trains, then evaluates
python -m src.train --evaluate outputs/runs/<run_name>
```

## 14. Conventions

- Paths and hyperparameters come from configs or CLI args; no hardcoded absolute paths.
- Seed `random`, `numpy`, `torch`; keep dataloaders deterministic where practical.
- E1-E3: never use PlantDoc for training/model selection. PD1: use only its dedicated train/val splits; keep the official test held out.
- Labels come only from dataset folder names; never generate or modify labels with a model.
- The team is new to ML: keep functions small and add short comments explaining *why*.
- Changes are reviewed before they are committed.

## 15. Progress report checklist

Template: `docs/Progress Report/main.tex`, about 4 pages. Due Nov 10.

1. (15%) Dataset properties and preprocessing: sections 3–6 (counts, leaf grouping, dedup, split, cap)
2. (10%) Introduction and previous work, at least 5 references (section 16)
3. (10%) Model inputs and augmentation: section 7
4. (20%) Model implementation, majority baseline, loss, optimizer: sections 8–9
5. (20%) Evaluation strategy, splits, metrics: sections 5 and 10
6. (20%) TA feedback and next steps: section 1 design, section 2 final-project scope
7. (5%) Team contributions

Submission: zip of report + code, with links to the datasets (over 50 MB).

## 16. References

1. Hughes, D. P., & Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060.
2. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. Frontiers in Plant Science, 7, 1419.
3. Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). PlantDoc: A dataset for visual plant disease detection. CoDS-COMAD 2020. DOI 10.1145/3371158.3371196.
4. Smart Detection of Tomato Leaf Diseases Using Transfer Learning-Based CNNs. Agriculture, 2023. https://www.mdpi.com/2077-0472/13/1/139
5. XSE-TomatoNet: Explainable lightweight network for tomato leaf disease classification. 2025. https://www.sciencedirect.com/science/article/pii/S221501612500007X

---

## Versioning

The version is `MAJOR.MINOR` and lives in the **Version** line at the top of this file.

- **Bump MINOR** (0.1 → 0.2) whenever the plan changes: scope, design, experiments, or a status update worth recording.
- **Bump MAJOR** (0.x → 1.0) for the plan as submitted with the final project.
- On every bump, update **Version** and **Last updated** at the top and add a row to the changelog below.

### Changelog

| Version | Date | Changes |
|---|---|---|
| 0.1 | 2026-11-05 | First version: scope reduced to the proposal and TA design; data prep, majority baseline, E1 and results notebook done. |
| 0.2 | 2026-11-24 | Separate ResNet18 fine-tuning module and shared training primitives; add two E3 configs, offline checks and runtime instructions. PlantDoc remains test-only for this implementation. |
| 0.3 | 2026-11-24 | Add PlantDoc archive extraction and portable path resolution for Windows-invalid filenames, preserving the original Simple CNN manifest. |
| 0.4 | 2026-11-30 | Record completed seed-0 ResNet18 experiments, reconcile E1/E2 with the submitted run outputs, and document validation and interpretation limits. |
| 0.5 | 2026-11-30 | Implement and run isolated PlantDoc adaptation from the E3 checkpoint; verify the fixed 513/129/68 split, held-out evaluation guards and initialization provenance; record completed seed-0 results and 20 passing regression tests. |
| 0.6 | 2026-12-04 | Publish curated formal checkpoints, complete run results and fixed manifests; add cross-platform snapshot checksums and teammate usage instructions. |
