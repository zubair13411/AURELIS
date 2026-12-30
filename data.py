"""Deterministic ImageFolder loaders for the AURELIS chest-X-ray experiment."""
from __future__ import annotations
import random
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from config import BATCH_SIZE, CLASS_NAMES, DATA_DIR, IMAGE_SIZE, NUM_WORKERS, SEED, VAL_FRACTION

_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]

def _build_transforms(image_size: int):
    train = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(_MEAN, _STD),
    ])
    evaluate = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(_MEAN, _STD),
    ])
    return train, evaluate

def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def make_loaders(
    data_dir: str | Path = DATA_DIR,
    batch_size: int = BATCH_SIZE,
    val_fraction: float = VAL_FRACTION,
    seed: int = SEED,
    image_size: int = IMAGE_SIZE,
    num_workers: int = NUM_WORKERS,
):
    """Return train, internal validation, untouched test loaders and class names."""
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if not 0.05 <= float(val_fraction) <= 0.5:
        raise ValueError("val_fraction must be between 0.05 and 0.5.")
    if image_size < 32:
        raise ValueError("image_size must be at least 32.")
    if not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError("num_workers cannot be negative.")
    data_dir = Path(data_dir)
    train_dir, test_dir = data_dir / "train", data_dir / "test"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            f"Expected ImageFolder directories at {train_dir} and {test_dir}. "
            "Run prepare_dataset.py or provide an existing train/test folder tree."
        )
    train_transform, eval_transform = _build_transforms(image_size)
    train_aug = datasets.ImageFolder(train_dir, transform=train_transform)
    train_eval = datasets.ImageFolder(train_dir, transform=eval_transform)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_transform)
    if train_aug.classes != CLASS_NAMES:
        raise ValueError(f"Expected train classes {CLASS_NAMES}, found {train_aug.classes}.")
    if train_aug.classes != test_ds.classes:
        raise ValueError("Train and test class folders must match exactly.")
    labels = np.asarray(train_aug.targets, dtype=np.int64)
    class_counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    if len(train_aug) < 4 or np.any(class_counts < 2):
        raise ValueError("Each training class needs at least two images for a stratified split.")
    if len(test_ds) == 0:
        raise ValueError("The test split contains no images.")
    indices = np.arange(len(train_aug))
    try:
        train_idx, val_idx = train_test_split(
            indices, test_size=val_fraction, random_state=seed, stratify=labels
        )
    except ValueError as exc:
        raise ValueError(f"Unable to create a stratified train/validation split: {exc}") from exc
    generator = torch.Generator().manual_seed(seed)
    loader_options = {
        "num_workers": num_workers,
        "worker_init_fn": _seed_worker if num_workers else None,
        "pin_memory": torch.cuda.is_available(),
    }
    train_dl = DataLoader(
        Subset(train_aug, train_idx), batch_size=batch_size, shuffle=True,
        generator=generator, **loader_options,
    )
    val_dl = DataLoader(
        Subset(train_eval, val_idx), batch_size=batch_size, shuffle=False,
        **loader_options,
    )
    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False, **loader_options)
    return train_dl, val_dl, test_dl, list(train_aug.classes)
