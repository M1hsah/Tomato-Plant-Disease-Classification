"""Train and evaluate tomato disease classifiers (everything except data prep).

Sections: utils, transforms, dataset, models, training, evaluation, CLI.
Reads the fixed split from data/manifest.csv (built once by src/prepare.py).

Usage:
    python -m src.train --config configs/E1.yaml              # every seed listed in the config
    python -m src.train --config configs/E1.yaml --seed 0     # one seed
    python -m src.train --config configs/E1.yaml --debug      # tiny subset, 1 epoch, nothing logged
    python -m src.train --config configs/E1.yaml --overfit    # sanity check: memorise 32 images
    python -m src.train --evaluate outputs/runs/<run_name>    # re-evaluate a saved run
"""

import argparse
import hashlib
import json
import random
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNGs without needing a display (Colab / servers)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

# EfficientNet
from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights
)

from src.data_paths import resolve_image_path
from src.prepare import LABELS, NUM_CLASSES
from src.prepare_plantdoc import validate_plantdoc_splits
from src.resnet18 import build_resnet18, fit_resnet18
from src.training import macro_f1, make_criterion, predict, train_one_epoch

# Defaults for every config key; an experiment YAML only needs to override what differs.
DEFAULT_CONFIG = {
    "experiment": "E1",
    "model": "simple_cnn",
    "train_source": "plantvillage",
    "init_checkpoint": None,
    "eval_sets": None,     # None keeps the original three PlantVillage-trained eval sets
    "aug": "none",
    "cap": 250,             # max PlantVillage training images per class; null = uncapped
    "seeds": [0, 1, 2],
    "epochs": 20,
    "batch_size": 32,
    "lr": 0.001,
    "pretrained": True,    # ResNet18 only; false is useful for offline smoke tests
    "warmup_epochs": 3,    # ResNet18: head-only epochs, included in epochs above
    "backbone_lr": 0.0001, # ResNet18: LR after unfreezing; lr is the head LR
    "weight_decay": 0.0001,
    "patience": 4,          # early stopping: epochs without val macro-F1 improvement
    "num_workers": 4,
    "n_bootstrap": 1000,    # resamples for the macro-F1 confidence interval
    "data_dir": "data/raw",
    "manifest": "data/manifest.csv",
    "output_dir": "outputs",
}

# The three sets every model is evaluated on (docs/DEVELOPMENT_PLAN.md, section 10).
EVAL_SETS = ["plantvillage_test", "plantdoc_field", "plantdoc_official_test"]


# =========================================================================== #
# Utils
# =========================================================================== #
def set_seed(seed: int) -> None:
    """Seed every random number generator we use, so runs are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(_worker_id: int) -> None:
    """Give each DataLoader worker its own reproducible seed (for random augmentations)."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device() -> torch.device:
    """Use a CUDA GPU (Colab), else Apple Silicon GPU, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    """Wait for queued GPU work to finish, so timings measure the real compute."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def load_config(path: Path) -> dict:
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(yaml.safe_load(Path(path).read_text()) or {})
    return cfg


def make_run_name(cfg: dict, seed: int) -> str:
    return f"{cfg['experiment']}_{cfg['model']}_aug-{cfg['aug']}_cap-{cfg['cap']}_s{seed}"


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# =========================================================================== #
# Transforms
# =========================================================================== #
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def to_normalized_tensor() -> list:
    return [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]


def get_transform(aug: str, train: bool) -> v2.Compose:
    """Image preprocessing by name: 'none', 'standard' or 'strong' (docs/DEVELOPMENT_PLAN.md, section 7).

    Evaluation always uses the plain resize + center crop, whatever `aug` is.
    """
    eval_tf = v2.Compose([v2.Resize(256), v2.CenterCrop(224), *to_normalized_tensor()])
    if not train or aug == "none":
        return eval_tf
    if aug == "standard":
        return v2.Compose([
            v2.RandomResizedCrop(224, scale=(0.6, 1.0)),
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            v2.RandomRotation(30),
            v2.ColorJitter(0.3, 0.3, 0.3, 0.05),
            *to_normalized_tensor(),
        ])
    if aug == "strong":
        # Goal: stop the model relying on PlantVillage's uniform backgrounds and lighting.
        return v2.Compose([
            v2.RandomResizedCrop(224, scale=(0.6, 1.0)),
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            v2.RandomRotation(30),
            v2.ColorJitter(0.5, 0.5, 0.5, 0.1),
            v2.RandomGrayscale(p=0.1),
            v2.RandomApply([v2.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0))], p=0.3),
            *to_normalized_tensor(),
            v2.RandomErasing(p=0.5),
        ])
    raise ValueError(f"unknown aug '{aug}'")


# =========================================================================== #
# Dataset
# =========================================================================== #
def get_split(manifest: pd.DataFrame, name: str, train_source: str = "plantvillage") -> pd.DataFrame:
    """Read legacy PV splits or the separately derived PD adaptation splits."""
    if train_source not in {"plantvillage", "plantdoc"}:
        raise ValueError(f"Unknown train_source: {train_source}")
    source = manifest["source"] == train_source
    pv = manifest["source"] == "plantvillage"
    pd_mask = manifest["source"] == "plantdoc"
    field = pd_mask & (manifest["split"] == "field_test")
    masks = {
        "train": source & (manifest["split"] == "train"),
        "val": source & (manifest["split"] == "val"),
        "plantvillage_test": pv & (manifest["split"] == "test"),
        "plantdoc_field": field,
        "plantdoc_official_test": pd_mask & manifest["split"].isin(["field_test", "test"])
                                 & (manifest["orig_split"] == "test"),
    }
    if name not in masks:
        raise ValueError(f"Unknown split: {name}")
    return manifest[masks[name]].reset_index(drop=True)


def get_eval_sets(cfg: dict) -> list[str]:
    """Keep old evaluation defaults; require the held-out protocol for PD training."""
    names = cfg.get("eval_sets")
    if names is None:
        names = EVAL_SETS
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        raise ValueError("eval_sets must be a non-empty list of distinct evaluation sets")
    if any(name not in EVAL_SETS for name in names):
        raise ValueError(f"Unknown eval_sets: {names}")
    if cfg.get("train_source", "plantvillage") == "plantdoc" and names != ["plantdoc_official_test"]:
        raise ValueError("PlantDoc training must evaluate only plantdoc_official_test; "
                         "the original 710-image plantdoc_field pool includes training/validation images")
    return list(names)


def validate_run_data(manifest: pd.DataFrame, cfg: dict) -> None:
    """Check data/source selection before fitting or evaluating a saved run."""
    source = cfg.get("train_source", "plantvillage")
    names = get_eval_sets(cfg)
    if source == "plantdoc":
        validate_plantdoc_splits(manifest)
        if cfg.get("cap") is not None:
            raise ValueError("PlantDoc adaptation uses cap: null and all training images")
    for name in ["train", "val", *names]:
        if get_split(manifest, name, source).empty:
            raise ValueError(f"Empty {name} split for train_source={source}; check the manifest")


def cap_per_class(frame: pd.DataFrame, cap: int | None, seed: int) -> pd.DataFrame:
    """Limit training images per class by sampling whole leaf groups.

    Sampling groups (not single images) means the cap counts distinct leaves
    rather than several photos of the same leaf. Classes already below the cap
    keep everything.
    """
    if cap is None:
        return frame
    rng = np.random.default_rng(seed)
    parts = []
    for _, sub in frame.groupby("label_idx"):
        sizes = sub.groupby("group_id").size()
        groups = np.sort(sub["group_id"].unique())
        rng.shuffle(groups)
        chosen, total = [], 0
        for g in groups:
            if total >= cap:
                break
            chosen.append(g)
            total += sizes[g]
        parts.append(sub[sub["group_id"].isin(chosen)])
    return pd.concat(parts).reset_index(drop=True)


class ManifestDataset(Dataset):
    """Loads images listed in a manifest frame. Labels come only from the manifest."""

    def __init__(self, frame: pd.DataFrame, data_dir: Path, transform):
        self.paths = [str(resolve_image_path(data_dir, p)) for p in frame["path"]]
        self.labels = frame["label_idx"].to_numpy()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.paths[i]) as img:
            image = img.convert("RGB")
        return self.transform(image), int(self.labels[i])


def make_loader(frame, cfg, transform, shuffle: bool, seed: int, device: torch.device) -> DataLoader:
    return DataLoader(
        ManifestDataset(frame, cfg["data_dir"], transform),
        batch_size=cfg["batch_size"],
        shuffle=shuffle,
        num_workers=cfg["num_workers"],
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=device.type == "cuda",
    )


def print_class_counts(name: str, frame: pd.DataFrame) -> None:
    counts = frame["label_idx"].value_counts().reindex(range(NUM_CLASSES), fill_value=0)
    print(f"{name}: {len(frame)} images  " + ", ".join(f"{LABELS[i]}={n}" for i, n in counts.items()))


# =========================================================================== #
# Models
# =========================================================================== #
def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """conv3x3 -> BatchNorm -> ReLU -> 2x2 maxpool (halves the image size)."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """Baseline trained from scratch: 4 conv blocks, global average pool, dropout, linear."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), conv_block(64, 128), conv_block(128, 256),
        )
        # Global average pooling makes the head independent of image size and
        # keeps the parameter count small (less overfitting than a big flatten + FC).
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.features(x)).flatten(1)
        return self.fc(self.dropout(x))


class MajorityClassifier(nn.Module):
    """Majority-vote baseline: ignores the image and always predicts the most
    common training class. Any real model must beat this to be learning anything.

    Its scores are the training class frequencies, so argmax is the majority
    class and top-2 is the two most common classes.
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        # A buffer (not a parameter): saved in the checkpoint, but never trained.
        self.register_buffer("log_prior", torch.zeros(num_classes))

    def fit(self, labels: np.ndarray) -> None:
        counts = np.bincount(labels, minlength=len(self.log_prior))
        prior = torch.tensor(counts / counts.sum(), dtype=torch.float32)
        self.log_prior.copy_(torch.log(prior.clamp_min(1e-12)))

    @property
    def majority_class(self) -> int:
        return int(self.log_prior.argmax())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.log_prior.expand(x.shape[0], -1)


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    if name == "majority":
        return MajorityClassifier(NUM_CLASSES)

    if name == "simple_cnn":
        return SimpleCNN(NUM_CLASSES)

    if name == "resnet18":
        return build_resnet18(NUM_CLASSES, pretrained=pretrained)

    if name == "efficientnet_b0":
        model = efficientnet_b0(
            weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None
        )

        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)

        return model

    raise ValueError(
        f"model '{name}' is not implemented "
        "(choose majority, simple_cnn, resnet18, or efficientnet_b0)"
    )


def initialize_model(cfg: dict) -> tuple[nn.Module, dict]:
    """Load complete adaptation weights, or follow the original initialization."""
    path = cfg.get("init_checkpoint")

    if not path:
        return build_model(
            cfg["model"],
            pretrained=cfg.get("pretrained", True)
        ), {}

    if cfg["model"] not in {"resnet18", "efficientnet_b0"}:
        raise ValueError(
            "init_checkpoint is supported for ResNet18 and EfficientNet-B0 only"
        )

    path = Path(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if "labels" in checkpoint and checkpoint["labels"] != LABELS:
        raise ValueError("Initial checkpoint class order differs from the current labels")

    model = build_model(cfg["model"], pretrained=False)
    model.load_state_dict(checkpoint["model"], strict=True)

    return model, {
        "init_checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "init_checkpoint_epoch": checkpoint.get("epoch")
    }


# =========================================================================== #
# Training
# =========================================================================== #
def train_run(cfg: dict, seed: int, debug: bool = False) -> Path:
    """Fit on the configured source, select on its validation set, then evaluate."""
    set_seed(seed)
    device = get_device()
    name = ("debug_" if debug else "") + make_run_name(cfg, seed)
    out = Path(cfg["output_dir"])
    run_dir = out / "runs" / name
    ckpt_path = out / "checkpoints" / f"{name}.pt"
    manifest = pd.read_csv(cfg["manifest"])
    validate_run_data(manifest, cfg)
    if cfg.get("init_checkpoint") and ckpt_path.resolve() == Path(cfg["init_checkpoint"]).resolve():
        raise ValueError("The training checkpoint must not overwrite the initialization checkpoint")
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {name}  (device: {device})")

    source = cfg.get("train_source", "plantvillage")
    train_df = cap_per_class(get_split(manifest, "train", source), cfg["cap"], seed)
    val_df = get_split(manifest, "val", source)
    epochs = cfg["epochs"]
    if debug:  # a few images per class, one epoch: just checks the code runs end to end
        train_df = train_df.groupby("label_idx").head(8)
        val_df = val_df.groupby("label_idx").head(4)
        epochs = 1
    print_class_counts("train", train_df)
    print_class_counts("val", val_df)

    train_loader = make_loader(train_df, cfg, get_transform(cfg["aug"], train=True), True, seed, device)
    val_loader = make_loader(val_df, cfg, get_transform(cfg["aug"], train=False), False, seed, device)

    model, init_metadata = initialize_model(cfg)
    model = model.to(device)
    params = count_params(model)
    print(f"model: {cfg['model']}, {params:,} parameters")

    if cfg["model"] == "majority":
        best_f1, best_epoch, history, train_time = fit_majority(model, train_df, val_df, ckpt_path)
    else:
        best_f1, best_epoch, history, train_time = fit_network(
            model, cfg, train_df, train_loader, val_loader, ckpt_path, device, epochs)

    run_cfg = {**cfg, **init_metadata, "seed": seed, "run_name": name, "debug": debug,
               "checkpoint": str(ckpt_path), "labels": LABELS,
               "manifest_sha256": hashlib.sha256(Path(cfg["manifest"]).read_bytes()).hexdigest(),
               "best_epoch": best_epoch, "best_val_macro_f1": best_f1, "params": params,
               "train_time_s": round(train_time, 1), "n_train": len(train_df), "n_val": len(val_df)}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(run_cfg, sort_keys=False))
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    print(f"best epoch {best_epoch} (val macro-F1 {best_f1:.3f}), trained in {train_time:.0f}s")

    evaluate_run(run_dir)
    return run_dir


def fit_majority(model, train_df, val_df, ckpt_path) -> tuple[float, int, list, float]:
    """'Training' the majority baseline is just counting the training labels."""
    start = time.perf_counter()
    model.fit(train_df["label_idx"].to_numpy())
    torch.save({"model": model.state_dict(), "epoch": 0}, ckpt_path)
    val_labels = val_df["label_idx"].to_numpy()
    val_f1 = macro_f1(val_labels, np.full(len(val_labels), model.majority_class))
    print(f"majority class: {LABELS[model.majority_class]}")
    return val_f1, 0, [], time.perf_counter() - start


def fit_network(model, cfg, train_df, train_loader, val_loader, ckpt_path, device,
                epochs) -> tuple[float, int, list, float]:
    """Gradient training with early stopping. Saves the best checkpoint and
    returns (best val macro-F1, best epoch, per-epoch history, seconds)."""
    if cfg["model"] == "resnet18":
        return fit_resnet18(model, cfg, train_df, train_loader, val_loader, ckpt_path, device, epochs)
    criterion = make_criterion(train_df, cfg["cap"], device)

    if cfg["model"] == "efficientnet_b0" and cfg.get("train_source") == "plantdoc":
        optimizer = torch.optim.AdamW(
            [
                {"params": model.features.parameters(),
                "lr": cfg["backbone_lr"]},
                {"params": model.classifier.parameters(),
                "lr": cfg["lr"]}
            ],
            weight_decay=cfg["weight_decay"]
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"]
        )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    # Select only on the configured source's validation set, never on its test set.
    best_f1, best_epoch, history = -1.0, 0, []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_probs, val_labels = predict(model, val_loader, device)
        val_f1 = macro_f1(val_labels, val_probs.argmax(1))
        val_acc = float((val_probs.argmax(1) == val_labels).mean())
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_acc": val_acc, "val_macro_f1": val_f1, "lr": scheduler.get_last_lr()[0]})
        scheduler.step()
        improved = val_f1 > best_f1
        if improved:
            best_f1, best_epoch = val_f1, epoch
            torch.save({"model": model.state_dict(), "epoch": epoch}, ckpt_path)
        print(f"epoch {epoch:2d}  loss {train_loss:.3f}  train acc {train_acc:.3f}  "
              f"val acc {val_acc:.3f}  val macro-F1 {val_f1:.3f}{'  *' if improved else ''}")
        if epoch - best_epoch >= cfg["patience"]:
            print(f"early stopping: no val improvement for {cfg['patience']} epochs")
            break
    return best_f1, best_epoch, history, time.perf_counter() - start


def overfit_check(cfg: dict, seed: int, steps: int = 200) -> None:
    """Sanity check before real experiments: a working model + training loop
    should be able to memorise a single batch of 32 images (~100% accuracy).
    If it cannot, something is broken (labels, transforms, loss, optimizer)."""
    set_seed(seed)
    device = get_device()
    manifest = pd.read_csv(cfg["manifest"])
    validate_run_data(manifest, cfg)
    batch_df = get_split(manifest, "train", cfg.get("train_source", "plantvillage")).groupby("label_idx").head(4)
    dataset = ManifestDataset(batch_df, cfg["data_dir"], get_transform("none", train=False))
    images = torch.stack([dataset[i][0] for i in range(len(dataset))]).to(device)
    labels = torch.tensor(dataset.labels, device=device)

    model, _ = initialize_model(cfg)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    criterion = nn.CrossEntropyLoss()
    print(f"Overfitting {len(labels)} images with {cfg['model']} on {device}")
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        if step % 25 == 0:
            model.eval()
            with torch.no_grad():
                acc = (model(images).argmax(1) == labels).float().mean().item()
            print(f"step {step:3d}  loss {loss.item():.4f}  acc {acc:.3f}")
    print("PASS: model can fit a single batch" if acc >= 0.95 else
          "FAIL: could not fit a single batch, check the pipeline before training")


# =========================================================================== #
# Evaluation
# =========================================================================== #
def bootstrap_ci(y_true, y_pred, n_boot: int, seed: int = 0) -> tuple[float, float]:
    """95% confidence interval for macro-F1 by resampling images with replacement.

    The PlantDoc sets are small, so a single macro-F1 number can move a lot by
    chance; the interval shows how much.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = [macro_f1(y_true[idx], y_pred[idx]) for idx in rng.integers(0, n, size=(n_boot, n))]
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def compute_metrics(probs: np.ndarray, labels: np.ndarray, n_boot: int) -> dict:
    preds = probs.argmax(1)
    top2 = np.argsort(-probs, axis=1)[:, :2]
    ci_low, ci_high = bootstrap_ci(labels, preds, n_boot)
    return {
        "accuracy": float((preds == labels).mean()),
        "macro_f1": macro_f1(labels, preds),
        "macro_f1_ci_low": ci_low,
        "macro_f1_ci_high": ci_high,
        "weighted_f1": float(f1_score(labels, preds, labels=range(NUM_CLASSES), average="weighted",
                                      zero_division=0)),
        "top2_acc": float((top2 == labels[:, None]).any(1).mean()),
        "n_images": int(len(labels)),
    }


def save_confusion(labels, preds, run_dir: Path, eval_set: str) -> None:
    """Confusion matrix as CSV (counts) and PNG (colour = row %, so small classes are readable)."""
    cm = confusion_matrix(labels, preds, labels=range(NUM_CLASSES))
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(run_dir / f"confusion_{eval_set}.csv")
    row_pct = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if row_pct[i, j] > 0.5 else "black")
    ax.set_xticks(range(NUM_CLASSES), LABELS, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(NUM_CLASSES), LABELS, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{run_dir.name}\n{eval_set}", fontsize=9)
    fig.tight_layout()
    fig.savefig(run_dir / f"confusion_{eval_set}.png", dpi=120)
    plt.close(fig)


@torch.no_grad()
def time_inference(model, device, n: int = 50) -> float:
    """Milliseconds per image at batch size 1 (as a phone app would run it)."""
    model.eval()
    x = torch.randn(1, 3, 224, 224, device=device)
    for _ in range(5):  # warm-up
        model(x)
    sync(device)
    start = time.perf_counter()
    for _ in range(n):
        model(x)
    sync(device)
    return (time.perf_counter() - start) / n * 1000


def append_results(rows: list[dict], path: Path) -> None:
    """Add this run's rows to results.csv, replacing any earlier rows for the same run."""
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old["run_name"].isin(new["run_name"])], new])
    new.to_csv(path, index=False)


def evaluate_run(run_dir: Path) -> dict:
    """Evaluate a saved run using its source-specific held-out protocol."""
    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    manifest_path = Path(cfg["manifest"])
    if cfg.get("manifest_sha256") and hashlib.sha256(manifest_path.read_bytes()).hexdigest() != cfg["manifest_sha256"]:
        raise ValueError("The manifest differs from the one used for training")
    if cfg.get("labels", LABELS) != LABELS:
        raise ValueError("Saved run class order differs from the current labels")
    manifest = pd.read_csv(manifest_path)
    validate_run_data(manifest, cfg)
    eval_sets = get_eval_sets(cfg)
    device = get_device()
    # A saved checkpoint contains all weights; evaluation must also work offline.
    model = build_model(cfg["model"], pretrained=False).to(device)
    model.load_state_dict(torch.load(cfg["checkpoint"], map_location=device)["model"])
    eval_tf = get_transform(cfg["aug"], train=False)

    metrics, rows = {}, []
    for eval_set in eval_sets:
        frame = get_split(manifest, eval_set)
        if cfg["debug"]:
            frame = frame.groupby("label_idx").head(4)
        probs, labels = predict(model, make_loader(frame, cfg, eval_tf, False, cfg["seed"], device), device)
        preds = probs.argmax(1)
        m = compute_metrics(probs, labels, cfg["n_bootstrap"])
        m["per_class"] = classification_report(labels, preds, labels=range(NUM_CLASSES), target_names=LABELS,
                                               zero_division=0, output_dict=True)
        (run_dir / f"report_{eval_set}.txt").write_text(classification_report(
            labels, preds, labels=range(NUM_CLASSES), target_names=LABELS, zero_division=0, digits=3))
        save_confusion(labels, preds, run_dir, eval_set)
        metrics[eval_set] = m
        rows.append({
            "run_name": cfg["run_name"], "experiment": cfg["experiment"], "model": cfg["model"],
            "aug": cfg["aug"], "cap": cfg["cap"], "seed": cfg["seed"], "eval_set": eval_set,
            **{k: m[k] for k in ["accuracy", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high",
                                 "weighted_f1", "top2_acc", "n_images"]},
            "params": cfg["params"], "train_time_s": cfg["train_time_s"],
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        })

    # The lab-to-field gap belongs only to the original PV-trained protocol.
    if "plantvillage_test" in metrics and "plantdoc_field" in metrics:
        metrics["domain_gap"] = metrics["plantvillage_test"]["macro_f1"] - metrics["plantdoc_field"]["macro_f1"]
    metrics["inference_ms_per_image"] = time_inference(model, device)
    metrics["device"] = str(device)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"\n{'eval set':<24}{'n':>5}{'acc':>8}{'macro-F1':>10}{'95% CI':>16}{'top-2':>8}")
    for eval_set in eval_sets:
        m = metrics[eval_set]
        print(f"{eval_set:<24}{m['n_images']:>5}{m['accuracy']:>8.3f}{m['macro_f1']:>10.3f}"
              f"{'[' + format(m['macro_f1_ci_low'], '.3f') + ', ' + format(m['macro_f1_ci_high'], '.3f') + ']':>16}"
              f"{m['top2_acc']:>8.3f}")
    if "domain_gap" in metrics:
        print(f"domain gap (PV test - PlantDoc field macro-F1): {metrics['domain_gap']:.3f}")
    print(f"inference: {metrics['inference_ms_per_image']:.1f} ms/image on {device}")

    if not cfg["debug"]:  # debug runs use tiny subsets, so keep them out of the results table
        append_results(rows, Path(cfg["output_dir"]) / "results.csv")
    return metrics


# =========================================================================== #
# CLI
# =========================================================================== #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="experiment YAML, e.g. configs/E1.yaml")
    parser.add_argument("--seed", type=int, help="run only this seed (default: all seeds in the config)")
    parser.add_argument("--debug", action="store_true", help="tiny subset, 1 epoch, CPU-friendly")
    parser.add_argument("--overfit", action="store_true", help="sanity check: fit one batch of 32 images")
    parser.add_argument("--evaluate", type=Path, metavar="RUN_DIR", help="re-evaluate a saved run")
    args = parser.parse_args()

    if args.evaluate:
        evaluate_run(args.evaluate)
        return
    if not args.config:
        parser.error("--config is required unless --evaluate is given")
    cfg = load_config(args.config)
    seeds = [args.seed] if args.seed is not None else cfg["seeds"]
    if args.overfit:
        overfit_check(cfg, seeds[0])
        return
    if args.debug:
        cfg["num_workers"] = 0  # avoids worker start-up cost for a tiny run
        seeds = seeds[:1]
    for seed in seeds:
        train_run(cfg, seed, debug=args.debug)


if __name__ == "__main__":
    main()
