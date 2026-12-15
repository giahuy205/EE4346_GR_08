"""Plotting utilities for learning curves, confusion matrices, and summary charts."""

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_learning_curves(
    histories: Dict[str, Dict[str, List[float]]],
    title: str,
    save_path: str,
) -> None:
    """Plot train/val accuracy and loss curves for multiple training modes."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for label, hist in histories.items():
        epochs = range(1, len(hist["train_acc"]) + 1)
        axes[0].plot(epochs, hist["val_acc"], marker="o", linewidth=2, label=f"{label} (Val)")
        axes[0].plot(epochs, hist["train_acc"], linestyle="--", alpha=0.5, label=f"{label} (Train)")

        axes[1].plot(epochs, hist["val_loss"], marker="o", linewidth=2, label=f"{label} (Val)")
        axes[1].plot(epochs, hist["train_loss"], linestyle="--", alpha=0.5, label=f"{label} (Train)")

    axes[0].set_title("Accuracy per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Loss per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str,
    save_path: str,
) -> None:
    """Plot and save a confusion matrix."""
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_comparison_summary(csv_path: str, save_path: str) -> None:
    """Plot grouped bar chart comparing Test Accuracy across architectures, datasets, fractions, and modes."""
    df = pd.read_csv(csv_path)
    if df.empty:
        return

    df["scenario"] = df["dataset"].str.upper() + " (" + (df["fraction"] * 100).astype(int).astype(str) + "%)"
    archs = list(df["arch"].unique())
    fig, axes = plt.subplots(1, len(archs), figsize=(7 * len(archs), 5.5), squeeze=False)

    for ax, arch in zip(axes[0], archs):
        sub = df[df["arch"] == arch]
        pivot = sub.pivot_table(index="scenario", columns="mode", values="test_acc", aggfunc="mean")
        pivot.plot(kind="bar", ax=ax, rot=15)
        ax.set_title(f"Backbone: {arch}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Test Accuracy")
        ax.set_xlabel("Dataset & Data Fraction")
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(title="Mode", fontsize=8)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=7.5, padding=2)

    fig.suptitle("Feature Extraction vs. Fine-tuning: Test Accuracy Comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_cost_vs_accuracy(csv_path: str, save_path: str) -> None:
    """Plot computational cost (Train Time, Peak VRAM) vs. Test Accuracy."""
    df = pd.read_csv(csv_path)
    if df.empty:
        return

    df_full = df[df["fraction"] == 1.0] if (df["fraction"] == 1.0).any() else df
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    combos = [("pet", "resnet50", "o"), ("pet", "mobilenet_v2", "^"), ("asl", "resnet50", "s"), ("asl", "mobilenet_v2", "D")]
    for ds, arch, marker in combos:
        sub = df_full[(df_full["dataset"] == ds) & (df_full["arch"] == arch)]
        if sub.empty:
            continue
        lbl = f"{ds.upper()} ({arch})"
        short_arch = "res50" if arch == "resnet50" else "mobv2"

        axes[0].scatter(sub["train_time_sec"], sub["test_acc"], s=85, marker=marker, label=lbl)
        for _, row in sub.iterrows():
            tag = f"{short_arch}:{row['mode'].replace('fine_tuning_', 'ft_')}"
            axes[0].annotate(tag, (row["train_time_sec"], row["test_acc"]), textcoords="offset points", xytext=(5, 4), fontsize=7.5)

        axes[1].scatter(sub["peak_vram_mb"], sub["test_acc"], s=85, marker=marker, label=lbl)
        for _, row in sub.iterrows():
            tag = f"{short_arch}:{row['mode'].replace('fine_tuning_', 'ft_')}"
            axes[1].annotate(tag, (row["peak_vram_mb"], row["test_acc"]), textcoords="offset points", xytext=(5, 4), fontsize=7.5)

    axes[0].set_title("Test Accuracy vs. Training Time (100% Data)")
    axes[0].set_xlabel("Total Training Time (seconds)")
    axes[0].set_ylabel("Test Accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Test Accuracy vs. Peak GPU VRAM (100% Data)")
    axes[1].set_xlabel("Peak GPU Memory (MB)")
    axes[1].set_ylabel("Test Accuracy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle("Trade-off: Accuracy vs. Computational Cost", fontsize=13, fontweight="bold")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
