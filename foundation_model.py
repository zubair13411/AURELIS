"""AURELIS self-supervised ResNet-18 foundation pretraining (SimCLR/NT-Xent)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import models, transforms

from config import CLASS_NAMES, DATA_DIR, IMAGE_SIZE
from training_utils import atomic_torch_save, atomic_json_save, set_seed


class TwoViewTransform:
    """Conservative radiograph augmentations; deliberately no horizontal flip."""
    def __init__(self, image_size: int = IMAGE_SIZE):
        self.view = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomApply([
                transforms.ColorJitter(brightness=0.12, contrast=0.12)
            ], p=0.7),
            transforms.RandomAffine(
                degrees=7, translate=(0.025, 0.025), scale=(0.95, 1.05),
                fill=0,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ])

    def __call__(self, image):
        return self.view(image), self.view(image)


class UnlabelledImageFolder(Dataset):
    """Read images from train/{class}; labels are intentionally discarded."""
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    def __init__(self, root: str | Path, transform=None):
        self.root = Path(root)
        self.transform = transform
        if not self.root.is_dir():
            raise FileNotFoundError(f"Unlabelled image directory not found: {self.root}")
        self.paths = sorted(
            p for p in self.root.rglob("*")
            if p.is_file() and p.suffix.lower() in self.extensions
        )
        if len(self.paths) < 2:
            raise ValueError("Self-supervised pretraining requires at least two images.")
        class_dirs = [p for p in self.root.iterdir() if p.is_dir()]
        if class_dirs and not set(p.name for p in class_dirs).issubset(set(CLASS_NAMES)):
            raise ValueError("Unexpected class directory found in the training image folder.")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")
            return self.transform(image) if self.transform else image


class SimCLRResNet18(nn.Module):
    """ResNet-18 image encoder with a two-layer contrastive projection head."""
    def __init__(self, projection_dim: int = 128):
        super().__init__()
        self.encoder = models.resnet18(weights=None)
        feature_dim = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        self.projector = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, projection_dim),
        )

    def forward(self, images):
        features = self.encoder(images)
        projections = F.normalize(self.projector(features), dim=1)
        return features, projections


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """Symmetric NT-Xent loss for two views of each sample."""
    if z1.ndim != 2 or z2.ndim != 2 or z1.shape != z2.shape:
        raise ValueError("Both projection batches must have the same [batch, features] shape.")
    if z1.shape[0] < 2:
        raise ValueError("NT-Xent requires a batch of at least two images.")
    if not 0 < temperature <= 1:
        raise ValueError("temperature must be in (0, 1].")
    z = F.normalize(torch.cat((z1, z2), dim=0), dim=1)
    similarity = torch.matmul(z, z.T) / temperature
    count = z1.shape[0]
    diagonal = torch.eye(2 * count, device=z.device, dtype=torch.bool)
    similarity = similarity.masked_fill(diagonal, torch.finfo(similarity.dtype).min)
    targets = torch.cat((
        torch.arange(count, 2 * count, device=z.device),
        torch.arange(0, count, device=z.device),
    ))
    return F.cross_entropy(similarity, targets)


def dataset_fingerprint(paths: list[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        stat = path.stat()
        digest.update(f"{path.relative_to(root).as_posix()}\\0{stat.st_size}\\0".encode())
        with path.open("rb") as image_file:
            for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def pretrain_foundation(
    *, data_dir: str | Path = DATA_DIR, output_dir: str | Path = "models/foundation",
    epochs: int = 5, batch_size: int = 32, learning_rate: float = 3e-4,
    temperature: float = 0.2, projection_dim: int = 128, seed: int = 42,
    num_workers: int = 0, max_samples: int | None = None,
    device_override: str | None = None,
) -> dict:
    if epochs < 1 or batch_size < 2 or learning_rate <= 0:
        raise ValueError("epochs and learning_rate must be positive; batch_size must be at least 2.")
    if num_workers < 0 or (max_samples is not None and max_samples < 2):
        raise ValueError("num_workers cannot be negative and max_samples must be at least 2.")
    set_seed(seed)
    train_root = Path(data_dir) / "train"
    dataset = UnlabelledImageFolder(train_root, transform=TwoViewTransform())
    if max_samples is not None and len(dataset) > max_samples:
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(len(dataset), generator=generator)[:max_samples].tolist()
        dataset = Subset(dataset, indices)
        fingerprint_paths = [UnlabelledImageFolder(train_root).paths[i] for i in indices]
    else:
        fingerprint_paths = dataset.paths
    if len(dataset) < batch_size:
        raise ValueError("The selected pretraining dataset must contain at least one full batch.")
    device = torch.device(device_override or ("cuda" if torch.cuda.is_available() else "cpu"))
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=num_workers, pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed),
    )
    model = SimCLRResNet18(projection_dim=projection_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, batches = 0.0, 0
        for view1, view2 in loader:
            view1, view2 = view1.to(device), view2.to(device)
            optimizer.zero_grad(set_to_none=True)
            _, z1 = model(view1)
            _, z2 = model(view2)
            loss = nt_xent_loss(z1, z2, temperature)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite contrastive loss at epoch {epoch}, batch {batches + 1}.")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu())
            batches += 1
        if batches == 0:
            raise RuntimeError("No full contrastive batches were produced.")
        scheduler.step()
        record = {
            "epoch": epoch, "nt_xent_loss": total_loss / batches,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "batches": batches, "images_seen": batches * batch_size,
        }
        history.append(record)
        print(
            f"Foundation epoch {epoch}/{epochs} | "
            f"nt_xent_loss={record['nt_xent_loss']:.5f} | batches={batches}",
            flush=True,
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "aurelis_resnet18_simclr.pt"
    payload = {
        "format": "aurelis-simclr-resnet18-v1",
        "architecture": "ResNet-18",
        "method": "SimCLR with NT-Xent",
        "encoder_state_dict": model.encoder.state_dict(),
        "projection_state_dict": model.projector.state_dict(),
        "projection_dim": projection_dim,
        "image_size": IMAGE_SIZE,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "temperature": temperature,
        "dataset_fingerprint_sha256": dataset_fingerprint(fingerprint_paths, train_root),
        "training_history": history,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
    }
    atomic_torch_save(payload, checkpoint_path)
    metadata = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "images_available": len(dataset),
        "dataset_fingerprint_sha256": payload["dataset_fingerprint_sha256"],
        "method": payload["method"], "architecture": payload["architecture"],
        "epochs": epochs, "batch_size": batch_size, "temperature": temperature,
        "projection_dim": projection_dim, "device": str(device),
        "elapsed_seconds": time.perf_counter() - started,
        "history": history,
        "limitations": [
            "Self-supervised pretraining is not clinical validation.",
            "The encoder requires downstream supervised evaluation before any performance claim.",
            "The training corpus is the pinned public dataset's training split only.",
        ],
    }
    atomic_json_save(metadata, output_dir / "foundation_metadata.json")
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Self-supervised SimCLR ResNet-18 foundation pretraining.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("models/foundation"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()
    print(json.dumps(pretrain_foundation(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
