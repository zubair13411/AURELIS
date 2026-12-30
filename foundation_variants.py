"""Supplemental masked-autoencoder and DINO-inspired ViT pretraining for AURELIS.

These methods are research implementations, not clinical models. The training dataset
is restricted to the training split; class labels are discarded by the pretraining loader.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from config import DATA_DIR, IMAGE_SIZE
from foundation_model import TwoViewTransform, UnlabelledImageFolder, dataset_fingerprint
from training_utils import atomic_json_save, atomic_torch_save, set_seed


class FoundationViTEncoder(nn.Module):
    """Compact configurable ViT encoder that returns a CLS-token embedding."""

    def __init__(
        self, *, image_size: int = IMAGE_SIZE, patch_size: int = 16,
        embed_dim: int = 192, depth: int = 4, num_heads: int = 3,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        if image_size < 1 or patch_size < 1 or image_size % patch_size:
            raise ValueError("image_size must be positive and divisible by patch_size.")
        if embed_dim < 1 or depth < 1 or num_heads < 1 or embed_dim % num_heads:
            raise ValueError("embed_dim and depth must be positive; embed_dim must divide by num_heads.")
        if mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive.")
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.embed_dim = int(embed_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.patch_embed = nn.Conv2d(
            3, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, self.embed_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=self.num_heads,
            dim_feedforward=int(self.embed_dim * self.mlp_ratio),
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer, num_layers=self.depth, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(self.embed_dim)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def config(self) -> dict:
        return {
            "image_size": self.image_size,
            "patch_size": self.patch_size,
            "embed_dim": self.embed_dim,
            "depth": self.depth,
            "num_heads": self.num_heads,
            "mlp_ratio": self.mlp_ratio,
        }

    def embed_patches(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("ViT input must have shape [batch, 3, height, width].")
        if images.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"Expected {self.image_size}x{self.image_size} images, got "
                f"{images.shape[-2]}x{images.shape[-1]}."
            )
        return self.patch_embed(images).flatten(2).transpose(1, 2)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        patches = self.embed_patches(images)
        cls = self.cls_token.expand(images.shape[0], -1, -1)
        tokens = torch.cat((cls, patches), dim=1) + self.pos_embed
        return self.norm(self.blocks(tokens))[:, 0]


def patchify(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Convert BCHW images into row-major flattened RGB patches."""
    if images.ndim != 4:
        raise ValueError("Images must have BCHW dimensions.")
    batch, channels, height, width = images.shape
    if height % patch_size or width % patch_size:
        raise ValueError("Image height and width must be divisible by patch_size.")
    return (
        images.reshape(
            batch, channels, height // patch_size, patch_size,
            width // patch_size, patch_size,
        )
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(batch, -1, patch_size * patch_size * channels)
    )


class MaskedAutoencoderViT(nn.Module):
    """MAE-style ViT with visible-token encoding and masked-patch reconstruction."""

    def __init__(
        self, *, image_size: int = IMAGE_SIZE, patch_size: int = 16,
        embed_dim: int = 192, depth: int = 4, num_heads: int = 3,
        mlp_ratio: float = 4.0, decoder_dim: int = 96,
        decoder_depth: int = 2, decoder_heads: int = 3,
    ):
        super().__init__()
        self.encoder = FoundationViTEncoder(
            image_size=image_size, patch_size=patch_size, embed_dim=embed_dim,
            depth=depth, num_heads=num_heads, mlp_ratio=mlp_ratio,
        )
        if decoder_dim < 1 or decoder_depth < 1 or decoder_heads < 1 or decoder_dim % decoder_heads:
            raise ValueError("Decoder dimensions must be positive and decoder_dim divisible by decoder_heads.")
        self.decoder_dim = int(decoder_dim)
        self.decoder_depth = int(decoder_depth)
        self.decoder_heads = int(decoder_heads)
        self.decoder_embed = nn.Linear(embed_dim, self.decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.decoder_dim))
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, self.encoder.num_patches + 1, self.decoder_dim)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self.decoder_dim, nhead=self.decoder_heads,
            dim_feedforward=self.decoder_dim * 4, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder_blocks = nn.TransformerEncoder(
            layer, num_layers=self.decoder_depth, enable_nested_tensor=False
        )
        self.decoder_norm = nn.LayerNorm(self.decoder_dim)
        patch_values = self.encoder.patch_size ** 2 * 3
        self.decoder_pred = nn.Linear(self.decoder_dim, patch_values)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)

    def forward(
        self, images: torch.Tensor, mask_ratio: float = 0.75
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not 0.0 < mask_ratio < 1.0:
            raise ValueError("mask_ratio must be strictly between 0 and 1.")
        patches = self.encoder.embed_patches(images)
        batch, count, width = patches.shape
        if count < 2:
            raise ValueError("MAE requires at least two image patches.")
        patches = patches + self.encoder.pos_embed[:, 1:, :]
        keep_count = max(1, min(count - 1, int(count * (1.0 - mask_ratio))))
        noise = torch.rand(batch, count, device=images.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :keep_count]
        visible = torch.gather(
            patches, 1, ids_keep.unsqueeze(-1).expand(-1, -1, width)
        )
        mask = torch.ones(batch, count, device=images.device)
        mask[:, :keep_count] = 0
        mask = torch.gather(mask, 1, ids_restore)

        cls = self.encoder.cls_token.expand(batch, -1, -1) + self.encoder.pos_embed[:, :1, :]
        encoded = self.encoder.norm(
            self.encoder.blocks(torch.cat((cls, visible), dim=1))
        )
        decoded = self.decoder_embed(encoded)
        visible_decoded = decoded[:, 1:, :]
        masked_tokens = self.mask_token.expand(batch, count - keep_count, -1)
        shuffled = torch.cat((visible_decoded, masked_tokens), dim=1)
        restored = torch.gather(
            shuffled, 1,
            ids_restore.unsqueeze(-1).expand(-1, -1, self.decoder_dim),
        )
        decoder_input = torch.cat((decoded[:, :1, :], restored), dim=1)
        decoder_input = decoder_input + self.decoder_pos_embed
        decoded_tokens = self.decoder_norm(self.decoder_blocks(decoder_input))
        prediction = self.decoder_pred(decoded_tokens[:, 1:, :])
        target = patchify(images, self.encoder.patch_size)
        per_patch_loss = (prediction - target).pow(2).mean(dim=-1)
        loss = (per_patch_loss * mask).sum() / mask.sum().clamp_min(1.0)
        return loss, prediction, mask


class DINOHead(nn.Module):
    """Projection head for teacher-student self-distillation."""

    def __init__(self, input_dim: int, hidden_dim: int = 256, bottleneck_dim: int = 128, output_dim: int = 512):
        super().__init__()
        if min(input_dim, hidden_dim, bottleneck_dim, output_dim) < 1:
            raise ValueError("DINO head dimensions must all be positive.")
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        self.last_layer = nn.Linear(bottleneck_dim, output_dim, bias=False)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.last_layer(F.normalize(self.mlp(embeddings), dim=-1))


class DINOVisionTransformer(nn.Module):
    """Two-view DINO-inspired ViT student with an EMA teacher and moving center."""

    def __init__(
        self, *, image_size: int = IMAGE_SIZE, patch_size: int = 16,
        embed_dim: int = 192, depth: int = 4, num_heads: int = 3,
        mlp_ratio: float = 4.0, hidden_dim: int = 256,
        bottleneck_dim: int = 128, output_dim: int = 512,
    ):
        super().__init__()
        self.student_encoder = FoundationViTEncoder(
            image_size=image_size, patch_size=patch_size, embed_dim=embed_dim,
            depth=depth, num_heads=num_heads, mlp_ratio=mlp_ratio,
        )
        self.student_head = DINOHead(embed_dim, hidden_dim, bottleneck_dim, output_dim)
        self.teacher_encoder = copy.deepcopy(self.student_encoder)
        self.teacher_head = copy.deepcopy(self.student_head)
        for parameter in self.teacher_encoder.parameters():
            parameter.requires_grad_(False)
        for parameter in self.teacher_head.parameters():
            parameter.requires_grad_(False)
        self.register_buffer("center", torch.zeros(1, output_dim))
        self.teacher_encoder.eval()
        self.teacher_head.eval()

    def student_forward(self, views: Iterable[torch.Tensor]) -> list[torch.Tensor]:
        return [
            self.student_head(self.student_encoder(view))
            for view in views
        ]

    @torch.no_grad()
    def teacher_forward(self, views: Iterable[torch.Tensor]) -> list[torch.Tensor]:
        self.teacher_encoder.eval()
        self.teacher_head.eval()
        return [
            self.teacher_head(self.teacher_encoder(view))
            for view in views
        ]

    @torch.no_grad()
    def update_teacher(self, momentum: float) -> None:
        if not 0.0 <= momentum < 1.0:
            raise ValueError("teacher momentum must be in [0, 1).")
        for student, teacher in zip(
            self.student_encoder.parameters(), self.teacher_encoder.parameters()
        ):
            teacher.mul_(momentum).add_(student, alpha=1.0 - momentum)
        for student, teacher in zip(self.student_head.parameters(), self.teacher_head.parameters()):
            teacher.mul_(momentum).add_(student, alpha=1.0 - momentum)

    @torch.no_grad()
    def update_center(self, teacher_logits: list[torch.Tensor], momentum: float = 0.9) -> None:
        if not 0.0 <= momentum < 1.0:
            raise ValueError("center momentum must be in [0, 1).")
        batch_center = torch.cat(teacher_logits, dim=0).mean(dim=0, keepdim=True)
        self.center.mul_(momentum).add_(batch_center, alpha=1.0 - momentum)


def dino_cross_view_loss(
    student_logits: list[torch.Tensor], teacher_logits: list[torch.Tensor],
    center: torch.Tensor, *, student_temperature: float = 0.1,
    teacher_temperature: float = 0.04,
) -> torch.Tensor:
    """Cross-view student/teacher distillation loss; matching view pairs are excluded."""
    if len(student_logits) < 2 or len(teacher_logits) < 2:
        raise ValueError("DINO cross-view loss requires at least two views.")
    if len(student_logits) != len(teacher_logits):
        raise ValueError("Student and teacher must provide the same number of views.")
    if student_temperature <= 0 or teacher_temperature <= 0:
        raise ValueError("DINO temperatures must be positive.")
    if center.ndim != 2 or center.shape[0] != 1:
        raise ValueError("DINO center must have shape [1, output_dim].")
    for student, teacher in zip(student_logits, teacher_logits):
        if student.shape != teacher.shape or student.ndim != 2 or student.shape[1] != center.shape[1]:
            raise ValueError("Student, teacher, and center logits have incompatible shapes.")
    teacher_probs = [
        F.softmax((logits - center) / teacher_temperature, dim=-1)
        for logits in teacher_logits
    ]
    student_log_probs = [
        F.log_softmax(logits / student_temperature, dim=-1)
        for logits in student_logits
    ]
    cross_view = [
        -(teacher_probs[t] * student_log_probs[s]).sum(dim=-1).mean()
        for s in range(len(student_logits))
        for t in range(len(teacher_logits))
        if s != t
    ]
    return torch.stack(cross_view).mean()


def _training_loader(
    data_dir: str | Path, *, image_size: int, batch_size: int,
    seed: int, num_workers: int, max_samples: int | None,
):
    train_root = Path(data_dir) / "train"
    base = UnlabelledImageFolder(train_root, transform=TwoViewTransform(image_size=image_size))
    if max_samples is not None:
        if max_samples < 2:
            raise ValueError("max_samples must be at least two.")
        if len(base) > max_samples:
            generator = torch.Generator().manual_seed(seed)
            indices = torch.randperm(len(base), generator=generator)[:max_samples].tolist()
            dataset = Subset(base, indices)
            paths = [base.paths[index] for index in indices]
        else:
            dataset, paths = base, base.paths
    else:
        dataset, paths = base, base.paths
    if len(dataset) < batch_size:
        raise ValueError("The selected pretraining dataset must contain at least one full batch.")
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=num_workers, generator=torch.Generator().manual_seed(seed),
    )
    return train_root, dataset, paths, loader


def _save_artifact(
    *, method: str, checkpoint: dict, dataset_count: int, fingerprint: str,
    history: list[dict], device: torch.device, output_dir: str | Path,
    elapsed_seconds: float,
) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out / f"aurelis_vit_{method}.pt"
    checkpoint["created_at"] = datetime.now(timezone.utc).isoformat()
    checkpoint["dataset_fingerprint_sha256"] = fingerprint
    checkpoint["training_history"] = history
    checkpoint["research_only"] = True
    atomic_torch_save(checkpoint, checkpoint_path)
    metadata = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "method": checkpoint["method"],
        "architecture": checkpoint["architecture"],
        "images_available": dataset_count,
        "dataset_fingerprint_sha256": fingerprint,
        "epochs": len(history),
        "device": str(device),
        "elapsed_seconds": elapsed_seconds,
        "history": history,
        "research_only": True,
        "limitations": [
            "Self-supervised representation learning is not clinical validation.",
            "Pretraining uses only the training split and discards class labels.",
            "Frozen-probe and downstream evaluation are required before comparing representations.",
        ],
    }
    atomic_json_save(metadata, out / f"aurelis_vit_{method}_metadata.json")
    return metadata


def pretrain_mae(
    *, data_dir: str | Path = DATA_DIR, output_dir: str | Path = "models/foundation",
    epochs: int = 5, batch_size: int = 32, learning_rate: float = 1e-4,
    mask_ratio: float = 0.75, seed: int = 42, num_workers: int = 0,
    max_samples: int | None = None, device_override: str | None = None,
    image_size: int = IMAGE_SIZE, patch_size: int = 16, embed_dim: int = 192,
    depth: int = 4, num_heads: int = 3, decoder_dim: int = 96,
    decoder_depth: int = 2, decoder_heads: int = 3,
) -> dict:
    if epochs < 1 or batch_size < 2 or learning_rate <= 0:
        raise ValueError("epochs and learning_rate must be positive; batch_size must be at least two.")
    if not 0 < mask_ratio < 1:
        raise ValueError("mask_ratio must be strictly between zero and one.")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")
    set_seed(seed)
    train_root, dataset, paths, loader = _training_loader(
        data_dir, image_size=image_size, batch_size=batch_size, seed=seed,
        num_workers=num_workers, max_samples=max_samples,
    )
    device = torch.device(device_override or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = MaskedAutoencoderViT(
        image_size=image_size, patch_size=patch_size, embed_dim=embed_dim,
        depth=depth, num_heads=num_heads, decoder_dim=decoder_dim,
        decoder_depth=decoder_depth, decoder_heads=decoder_heads,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.05)
    history, started = [], time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total, batches = 0.0, 0
        for view1, _ in loader:
            view1 = view1.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = model(view1, mask_ratio=mask_ratio)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite MAE loss at epoch {epoch}, batch {batches + 1}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total += float(loss.detach().cpu())
            batches += 1
        if not batches:
            raise RuntimeError("MAE pretraining produced no full batches.")
        history.append({"epoch": epoch, "masked_reconstruction_loss": total / batches, "batches": batches})
    config = model.encoder.config()
    return _save_artifact(
        method="mae",
        checkpoint={
            "format": "aurelis-vit-mae-v1",
            "method": "Masked Autoencoder (MAE-style)",
            "architecture": "Configurable Vision Transformer",
            "encoder_config": config,
            "decoder_config": {
                "decoder_dim": decoder_dim, "decoder_depth": decoder_depth,
                "decoder_heads": decoder_heads, "mask_ratio": mask_ratio,
            },
            "encoder_state_dict": model.encoder.state_dict(),
            "full_model_state_dict": model.state_dict(),
            "seed": seed, "batch_size": batch_size, "learning_rate": learning_rate,
        },
        dataset_count=len(dataset), fingerprint=dataset_fingerprint(paths, train_root),
        history=history, device=device, output_dir=output_dir,
        elapsed_seconds=time.perf_counter() - started,
    )


def pretrain_dino(
    *, data_dir: str | Path = DATA_DIR, output_dir: str | Path = "models/foundation",
    epochs: int = 5, batch_size: int = 32, learning_rate: float = 2e-4,
    student_temperature: float = 0.1, teacher_temperature: float = 0.04,
    teacher_momentum: float = 0.996, center_momentum: float = 0.9,
    seed: int = 42, num_workers: int = 0, max_samples: int | None = None,
    device_override: str | None = None, image_size: int = IMAGE_SIZE,
    patch_size: int = 16, embed_dim: int = 192, depth: int = 4,
    num_heads: int = 3, hidden_dim: int = 256, bottleneck_dim: int = 128,
    output_dim: int = 512,
) -> dict:
    if epochs < 1 or batch_size < 2 or learning_rate <= 0:
        raise ValueError("epochs and learning_rate must be positive; batch_size must be at least two.")
    if student_temperature <= 0 or teacher_temperature <= 0:
        raise ValueError("DINO temperatures must be positive.")
    if not 0 <= teacher_momentum < 1 or not 0 <= center_momentum < 1:
        raise ValueError("EMA and center momentum values must be in [0, 1).")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")
    set_seed(seed)
    train_root, dataset, paths, loader = _training_loader(
        data_dir, image_size=image_size, batch_size=batch_size, seed=seed,
        num_workers=num_workers, max_samples=max_samples,
    )
    device = torch.device(device_override or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = DINOVisionTransformer(
        image_size=image_size, patch_size=patch_size, embed_dim=embed_dim,
        depth=depth, num_heads=num_heads, hidden_dim=hidden_dim,
        bottleneck_dim=bottleneck_dim, output_dim=output_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        list(model.student_encoder.parameters()) + list(model.student_head.parameters()),
        lr=learning_rate, weight_decay=0.04,
    )
    history, started = [], time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        model.teacher_encoder.eval()
        model.teacher_head.eval()
        total, batches = 0.0, 0
        for view1, view2 in loader:
            view1, view2 = view1.to(device), view2.to(device)
            optimizer.zero_grad(set_to_none=True)
            student_logits = model.student_forward((view1, view2))
            teacher_logits = model.teacher_forward((view1, view2))
            loss = dino_cross_view_loss(
                student_logits, teacher_logits, model.center,
                student_temperature=student_temperature,
                teacher_temperature=teacher_temperature,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite DINO loss at epoch {epoch}, batch {batches + 1}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.student_encoder.parameters()) + list(model.student_head.parameters()),
                max_norm=1.0,
            )
            optimizer.step()
            model.update_teacher(teacher_momentum)
            model.update_center(teacher_logits, momentum=center_momentum)
            total += float(loss.detach().cpu())
            batches += 1
        if not batches:
            raise RuntimeError("DINO pretraining produced no full batches.")
        history.append({"epoch": epoch, "cross_view_distillation_loss": total / batches, "batches": batches})
    config = model.student_encoder.config()
    return _save_artifact(
        method="dino",
        checkpoint={
            "format": "aurelis-vit-dino-v1",
            "method": "DINO-inspired EMA teacher-student self-distillation",
            "architecture": "Configurable Vision Transformer",
            "encoder_config": config,
            "head_config": {
                "hidden_dim": hidden_dim, "bottleneck_dim": bottleneck_dim,
                "output_dim": output_dim, "student_temperature": student_temperature,
                "teacher_temperature": teacher_temperature,
                "teacher_momentum": teacher_momentum, "center_momentum": center_momentum,
            },
            "encoder_state_dict": model.student_encoder.state_dict(),
            "teacher_encoder_state_dict": model.teacher_encoder.state_dict(),
            "student_head_state_dict": model.student_head.state_dict(),
            "teacher_head_state_dict": model.teacher_head.state_dict(),
            "center": model.center.detach().cpu(),
            "seed": seed, "batch_size": batch_size, "learning_rate": learning_rate,
        },
        dataset_count=len(dataset), fingerprint=dataset_fingerprint(paths, train_root),
        history=history, device=device, output_dir=output_dir,
        elapsed_seconds=time.perf_counter() - started,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run MAE-style or DINO-inspired ViT self-supervised AURELIS pretraining."
    )
    parser.add_argument("--method", choices=("mae", "dino"), required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("models/foundation"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--embed-dim", type=int, default=192)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=3)
    parser.add_argument("--mask-ratio", type=float, default=0.75)
    args = parser.parse_args()
    common = {
        "data_dir": args.data_dir, "output_dir": args.output_dir,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "seed": args.seed, "num_workers": args.num_workers,
        "max_samples": args.max_samples, "device_override": args.device,
        "image_size": args.image_size, "patch_size": args.patch_size,
        "embed_dim": args.embed_dim, "depth": args.depth, "num_heads": args.num_heads,
    }
    if args.method == "mae":
        result = pretrain_mae(
            **common, mask_ratio=args.mask_ratio,
            **({"learning_rate": args.learning_rate} if args.learning_rate is not None else {}),
        )
    else:
        result = pretrain_dino(
            **common,
            **({"learning_rate": args.learning_rate} if args.learning_rate is not None else {}),
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
