"""Dataset preparation and DataLoader utilities for Oxford-IIIT Pet and ASL Alphabet."""

import os
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from src.config import (
    ASL_SELECTED_CLASSES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PET_SELECTED_BREEDS,
)


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _normalize_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def get_transforms(dataset_name: str, img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform) tailored for each dataset."""
    if dataset_name == "pet":
        train_tf = transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomCrop((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    elif dataset_name == "asl":
        # Do NOT horizontally flip ASL signs as left/right orientation can alter meaning
        train_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomRotation(degrees=12),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    else:
        raise ValueError(f"Unknown dataset_name: {dataset_name}")

    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


class IndexedSubsetDataset(Dataset):
    """Wrap an existing dataset or file list with custom indices, label map, and transform."""

    def __init__(self, samples: Sequence[Tuple[str, int]], transform=None):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def _stratified_subsample(
    samples: List[Tuple[str, int]],
    fraction: float,
    seed: int,
) -> List[Tuple[str, int]]:
    if fraction >= 1.0:
        return samples
    labels = [s[1] for s in samples]
    indices = np.arange(len(samples))
    sub_idx, _ = train_test_split(
        indices,
        train_size=fraction,
        stratify=labels,
        random_state=seed,
    )
    return [samples[i] for i in sub_idx]


def prepare_pet_dataloaders(
    data_dir: str = "./data",
    fraction: float = 1.0,
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 2,
    seed: int = 42,
    selected_breeds: Sequence[str] = PET_SELECTED_BREEDS,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Download Oxford-IIIT Pet, filter to popular breeds, and return DataLoaders."""
    set_seed(seed)
    os.makedirs(data_dir, exist_ok=True)

    trainval_raw = datasets.OxfordIIITPet(root=data_dir, split="trainval", download=True)
    test_raw = datasets.OxfordIIITPet(root=data_dir, split="test", download=True)

    target_set = {_normalize_name(b) for b in selected_breeds}
    raw_idx_to_new: Dict[int, int] = {}
    class_names: List[str] = []

    for raw_idx, raw_name in enumerate(trainval_raw.classes):
        if _normalize_name(raw_name) in target_set:
            raw_idx_to_new[raw_idx] = len(class_names)
            class_names.append(raw_name)

    if not class_names:
        raise RuntimeError("No matching breeds found in OxfordIIITPet.")

    trainval_samples = [
        (str(path), raw_idx_to_new[label])
        for path, label in zip(trainval_raw._images, trainval_raw._labels)
        if label in raw_idx_to_new
    ]
    test_samples = [
        (str(path), raw_idx_to_new[label])
        for path, label in zip(test_raw._images, test_raw._labels)
        if label in raw_idx_to_new
    ]

    tv_labels = [s[1] for s in trainval_samples]
    train_samples, val_samples = train_test_split(
        trainval_samples,
        test_size=0.15,
        stratify=tv_labels,
        random_state=seed,
    )
    train_samples = _stratified_subsample(train_samples, fraction=fraction, seed=seed)

    train_tf, eval_tf = get_transforms("pet", img_size=img_size)
    train_ds = IndexedSubsetDataset(train_samples, transform=train_tf)
    val_ds = IndexedSubsetDataset(val_samples, transform=eval_tf)
    test_ds = IndexedSubsetDataset(test_samples, transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader, class_names


def _find_asl_train_root(base_dir: Path) -> Path:
    """Locate the directory containing A, B, C... folders inside Kaggle ASL Alphabet."""
    candidates = [
        base_dir / "asl_alphabet_train" / "asl_alphabet_train",
        base_dir / "asl_alphabet_train",
        base_dir,
    ]
    for cand in candidates:
        if cand.is_dir() and (cand / "A").is_dir():
            return cand
    raise FileNotFoundError(f"Could not locate ASL class folders under {base_dir}")


def prepare_asl_dataloaders(
    data_dir: str = "./data/asl",
    fraction: float = 1.0,
    max_per_class: int = 400,
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 2,
    seed: int = 42,
    selected_classes: Sequence[str] = ASL_SELECTED_CLASSES,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Download/load ASL Alphabet from Kaggle, subsample classes, and return DataLoaders."""
    set_seed(seed)
    data_path = Path(data_dir)

    if not data_path.exists() or not any(data_path.iterdir()):
        import kagglehub

        downloaded_path = kagglehub.dataset_download("grassknoted/asl-alphabet")
        asl_root = _find_asl_train_root(Path(downloaded_path))
    else:
        asl_root = _find_asl_train_root(data_path)

    rng = random.Random(seed)
    class_names = list(selected_classes)
    all_samples: List[Tuple[str, int]] = []

    for label_idx, cls_name in enumerate(class_names):
        cls_dir = asl_root / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing ASL class folder: {cls_dir}")
        img_files = sorted([str(p) for p in cls_dir.glob("*.jpg")])
        if len(img_files) > max_per_class:
            img_files = rng.sample(img_files, max_per_class)
        all_samples.extend((p, label_idx) for p in img_files)

    all_labels = [s[1] for s in all_samples]
    train_samples, temp_samples = train_test_split(
        all_samples,
        test_size=0.30,
        stratify=all_labels,
        random_state=seed,
    )
    temp_labels = [s[1] for s in temp_samples]
    val_samples, test_samples = train_test_split(
        temp_samples,
        test_size=0.50,
        stratify=temp_labels,
        random_state=seed,
    )

    train_samples = _stratified_subsample(train_samples, fraction=fraction, seed=seed)

    train_tf, eval_tf = get_transforms("asl", img_size=img_size)
    train_ds = IndexedSubsetDataset(train_samples, transform=train_tf)
    val_ds = IndexedSubsetDataset(val_samples, transform=eval_tf)
    test_ds = IndexedSubsetDataset(test_samples, transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader, class_names
