"""Training and evaluation loop with AMP support, checkpointing, and metrics."""

import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer = None,
    scaler: torch.amp.GradScaler = None,
    use_amp: bool = True,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    amp_enabled = use_amp and device.type == "cuda"

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                outputs = model(images)
                loss = criterion(outputs, labels)

            if is_train:
                if scaler is not None and amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            preds = outputs.argmax(dim=1)
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (preds == labels).sum().item()
            total_samples += batch_size

    avg_loss = total_loss / max(total_samples, 1)
    avg_acc = total_correct / max(total_samples, 1)
    return avg_loss, avg_acc


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float, np.ndarray]:
    """Evaluate model and return (accuracy, macro_f1, confusion_matrix)."""
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    acc = float(accuracy_score(all_labels, all_preds))
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    cm = confusion_matrix(all_labels, all_preds)
    return acc, macro_f1, cm


def train_and_evaluate(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epochs: int,
    save_path: str,
    class_names: List[str],
    arch: str,
    mode: str,
    use_amp: bool = True,
) -> Dict:
    """Train model, checkpoint best val accuracy, and evaluate on test set."""
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda") if (use_amp and device.type == "cuda") else None

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.time()
    for epoch in tqdm(range(1, epochs + 1), desc=f"{arch}/{mode}", leave=False):
        train_loss, train_acc = _run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer, scaler=scaler, use_amp=use_amp
        )
        val_loss, val_acc = _run_epoch(
            model, val_loader, criterion, device, optimizer=None, scaler=None, use_amp=use_amp
        )

        if scheduler is not None:
            scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "arch": arch,
                    "mode": mode,
                    "best_val_acc": best_val_acc,
                },
                save_file,
            )

    total_time = time.time() - start_time
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    # Load best checkpoint for test evaluation
    checkpoint = torch.load(save_file, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_acc, test_f1, cm = evaluate_model(model, test_loader, device)

    return {
        "history": history,
        "best_val_acc": best_val_acc,
        "test_acc": test_acc,
        "test_macro_f1": test_f1,
        "confusion_matrix": cm,
        "train_time_sec": total_time,
        "time_per_epoch_sec": total_time / max(epochs, 1),
        "peak_vram_mb": peak_vram_mb,
        "checkpoint_path": str(save_file),
    }
