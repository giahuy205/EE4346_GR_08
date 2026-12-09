"""Model builders, layer freezing strategies, and differential LR optimizers."""

from typing import Tuple

import torch
import torch.nn as nn
from torchvision import models


VALID_ARCHS = ("resnet50", "mobilenet_v2")
VALID_MODES = ("scratch", "feature_extraction", "fine_tuning_partial", "fine_tuning_full")


def _replace_classifier(model: nn.Module, arch: str, num_classes: int) -> None:
    if arch == "resnet50":
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, num_classes),
        )
    elif arch == "mobilenet_v2":
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, num_classes),
        )
    else:
        raise ValueError(f"Unsupported architecture: {arch}")


def _configure_trainable_layers(model: nn.Module, arch: str, mode: str) -> None:
    if mode in ("scratch", "fine_tuning_full"):
        for param in model.parameters():
            param.requires_grad = True
        return

    # Freeze all backbone parameters first
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze classifier head
    head = model.fc if arch == "resnet50" else model.classifier
    for param in head.parameters():
        param.requires_grad = True

    if mode == "fine_tuning_partial":
        if arch == "resnet50":
            for param in model.layer4.parameters():
                param.requires_grad = True
        elif arch == "mobilenet_v2":
            for block in model.features[-3:]:
                for param in block.parameters():
                    param.requires_grad = True


def build_model(arch: str = "resnet50", num_classes: int = 10, mode: str = "feature_extraction") -> nn.Module:
    """Build a CNN model configured for scratch, feature extraction, or fine-tuning."""
    if arch not in VALID_ARCHS:
        raise ValueError(f"arch must be one of {VALID_ARCHS}, got {arch}")
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode}")

    use_pretrained = mode != "scratch"

    if arch == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if use_pretrained else None
        model = models.resnet50(weights=weights)
    else:
        weights = models.MobileNet_V2_Weights.DEFAULT if use_pretrained else None
        model = models.mobilenet_v2(weights=weights)

    _replace_classifier(model, arch, num_classes)
    _configure_trainable_layers(model, arch, mode)
    return model


def get_target_conv_layer(model: nn.Module, arch: str) -> nn.Module:
    """Return the last convolutional layer for Grad-CAM."""
    if arch == "resnet50":
        return model.layer4[-1]
    if arch == "mobilenet_v2":
        return model.features[-1]
    raise ValueError(f"Unsupported architecture: {arch}")


def build_optimizer(
    model: nn.Module,
    arch: str,
    mode: str,
    lr_head: float = 1e-3,
    lr_backbone: float = 1e-4,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    """Create AdamW optimizer with differential learning rate for fine-tuning."""
    if mode in ("scratch", "feature_extraction"):
        trainable = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(trainable, lr=lr_head, weight_decay=weight_decay)

    head_module = model.fc if arch == "resnet50" else model.classifier
    head_param_ids = {id(p) for p in head_module.parameters()}

    backbone_params = [
        p for p in model.parameters() if p.requires_grad and id(p) not in head_param_ids
    ]
    head_params = [p for p in head_module.parameters() if p.requires_grad]

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr_backbone})
    if head_params:
        param_groups.append({"params": head_params, "lr": lr_head})

    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
