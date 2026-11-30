"""Training primitives shared by Simple CNN and ResNet18.

This module does not import the CLI, so model-specific trainers can reuse these
functions without importing src.train or creating a circular dependency.
"""

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

from src.prepare import NUM_CLASSES


def make_criterion(train_df, cap, device) -> nn.CrossEntropyLoss:
    """Keep the existing loss rule: balance classes only for uncapped training."""
    weight = None
    if cap is None:
        weights = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=train_df["label_idx"])
        weight = torch.tensor(weights, dtype=torch.float32, device=device)
    return nn.CrossEntropyLoss(weight=weight)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device,
                    freeze_batch_norm: bool = False) -> tuple[float, float]:
    """One pass over training data; optionally preserve pretrained BN statistics."""
    model.train()
    if freeze_batch_norm:
        # requires_grad=False alone does not freeze BatchNorm running statistics.
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        seen += len(labels)
    return total_loss / seen, correct / seen


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Class probabilities and true labels in loader order (also used by evaluation)."""
    model.eval()
    probs, labels = [], []
    for images, y in loader:
        probs.append(torch.softmax(model(images.to(device)), dim=1).float().cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-F1 over all eight classes, including absent classes as zero.

    The numpy implementation is shared by validation and evaluation's bootstrap
    so their scores use exactly the same class handling.
    """
    cm = np.bincount(y_true * NUM_CLASSES + y_pred, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(NUM_CLASSES), where=denom > 0)
    return float(f1.mean())
