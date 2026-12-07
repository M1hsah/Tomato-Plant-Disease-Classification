"""ResNet18 construction and fine-tuning on the configured training source.

Run through the shared CLI, for example:
    python -m src.train --config configs/E3_resnet18_none.yaml

The caller supplies disjoint train/val loaders. Data preparation, the CLI,
and final evaluation remain in the existing pipeline.
"""

import time

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from src.prepare import LABELS, NUM_CLASSES
from src.training import macro_f1, make_criterion, predict, train_one_epoch


def build_resnet18(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """Use ImageNet weights for training, or weights=None before loading a checkpoint."""
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    try:
        model = resnet18(weights=weights)
    except (OSError, RuntimeError) as exc:
        if not pretrained:
            raise
        raise RuntimeError(
            "Could not load ResNet18 ImageNet weights. Check the network connection "
            "and torchvision's weight cache, then retry. No random-weight fallback "
            "was used. For offline pipeline checks only, set pretrained: false."
        ) from exc
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def fit_resnet18(model, cfg, train_df, train_loader, val_loader, ckpt_path, device,
                 epochs) -> tuple[float, int, list, float]:
    """Fit the head, then fine-tune all layers; return the shared trainer result.

    epochs includes warm-up. Short/debug runs can end during warm-up. The best
    checkpoint is selected across both stages using the supplied val macro-F1.
    One optimizer preserves the head's AdamW state when the backbone is unfrozen.
    """
    warmup = cfg.get("warmup_epochs", 3)
    backbone_lr = cfg.get("backbone_lr", 0.0001)
    if not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup_epochs must be a non-negative integer")
    if epochs < 1 or cfg["lr"] <= 0 or backbone_lr <= 0:
        raise ValueError("epochs, lr, and backbone_lr must be positive")
    warmup = min(warmup, epochs)

    backbone = [p for name, p in model.named_parameters() if not name.startswith("fc.")]
    for parameter in backbone:
        parameter.requires_grad_(warmup == 0)
    criterion = make_criterion(train_df, cfg["cap"], device)
    optimizer = torch.optim.AdamW([
        {"params": model.fc.parameters(), "lr": cfg["lr"]},
        {"params": backbone, "lr": backbone_lr},
    ], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    scheduler = None
    best_f1, best_epoch, stale_epochs, history = -1.0, 0, 0, []
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        frozen = epoch <= warmup
        if epoch == warmup + 1:
            for parameter in backbone:
                parameter.requires_grad_(True)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - warmup)
            # Give fine-tuning its own patience window, even if warm-up was best.
            stale_epochs = 0

        head_lr, current_backbone_lr = [group["lr"] for group in optimizer.param_groups]
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, freeze_batch_norm=frozen)
        val_probs, val_labels = predict(model, val_loader, device)
        val_preds = val_probs.argmax(1)
        val_f1 = macro_f1(val_labels, val_preds)
        val_acc = float((val_preds == val_labels).mean())
        stage = "head" if frozen else "finetune"
        history.append({
            "epoch": epoch, "stage": stage, "train_loss": train_loss, "train_acc": train_acc,
            "val_acc": val_acc, "val_macro_f1": val_f1, "lr": head_lr,
            "head_lr": head_lr, "backbone_lr": 0.0 if frozen else current_backbone_lr,
        })
        if scheduler is not None:
            scheduler.step()

        improved = val_f1 > best_f1
        if improved:
            best_f1, best_epoch, stale_epochs = val_f1, epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "labels": LABELS}, ckpt_path)
        elif not frozen:
            stale_epochs += 1
        print(f"epoch {epoch:2d}  {stage:<8}  loss {train_loss:.3f}  train acc {train_acc:.3f}  "
              f"val acc {val_acc:.3f}  val macro-F1 {val_f1:.3f}{'  *' if improved else ''}")
        if not frozen and stale_epochs >= cfg["patience"]:
            print(f"early stopping: no val improvement for {cfg['patience']} fine-tuning epochs")
            break

    return best_f1, best_epoch, history, time.perf_counter() - start
