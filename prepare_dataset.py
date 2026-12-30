"""Download the documented public AURELIS dataset mirror into ImageFolder folders."""
from __future__ import annotations
import argparse
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from config import HF_DATASET_ID, HF_DATASET_LICENSE, HF_DATASET_REVISION

def export_dataset_to_imagefolder(dataset, output_dir: str | Path, *, force: bool = False) -> dict:
    """Materialize dataset splits as train/test/validation/{NORMAL,PNEUMONIA} folders."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not force:
        raise FileExistsError(f"Output directory is not empty: {output_dir}. Use --force to replace it.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.staging.", dir=output_dir.parent))
    class_names = list(dataset["train"].features["label"].names)
    if class_names != ["NORMAL", "PNEUMONIA"]:
        shutil.rmtree(staging, ignore_errors=True)
        raise ValueError(f"Unexpected dataset class order: {class_names}")
    counts = {}
    try:
        split_map = {"train": "train", "test": "test", "validation": "validation"}
        for source_split, destination_split in split_map.items():
            if source_split not in dataset:
                continue
            counts[destination_split] = {name: 0 for name in class_names}
            for class_name in class_names:
                (staging / destination_split / class_name).mkdir(parents=True, exist_ok=True)
            for index, row in enumerate(dataset[source_split]):
                label_id = int(row["label"])
                if label_id not in (0, 1):
                    raise ValueError(f"Invalid label {label_id} in split {source_split}, row {index}.")
                class_name = class_names[label_id]
                image = row["image"]
                if image is None:
                    raise ValueError(f"Missing image in split {source_split}, row {index}.")
                image_dir = staging / destination_split / class_name
                image_dir.mkdir(parents=True, exist_ok=True)
                image.convert("RGB").save(image_dir / f"{destination_split}_{index:06d}.jpg", format="JPEG", quality=95)
                counts[destination_split][class_name] += 1
        metadata = {
            "dataset_id": HF_DATASET_ID, "revision": HF_DATASET_REVISION,
            "license": HF_DATASET_LICENSE,
            "citation": "Kermany, Daniel; Zhang, Kang; Goldbaum, Michael (2018), Mendeley Data V2, doi:10.17632/rscbjbr9sj.2",
            "source_url": "https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia",
            "counts": counts, "prepared_at": datetime.now(timezone.utc).isoformat(),
            "note": "A public mirror of the Chest X-Ray Images (Pneumonia) dataset. Research use only; keep original split boundaries.",
        }
        (staging / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if output_dir.exists():
            shutil.rmtree(output_dir)
        staging.replace(output_dir)
        return metadata
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

def prepare_dataset(output_dir: str | Path, *, force: bool = False) -> dict:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Dataset download requires the datasets package from requirements-training.txt.") from exc
    dataset = load_dataset(HF_DATASET_ID, revision=HF_DATASET_REVISION)
    return export_dataset_to_imagefolder(dataset, output_dir, force=force)

def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare the public AURELIS chest-X-ray dataset mirror.")
    parser.add_argument("--output", type=Path, default=Path("data/chest_xray"))
    parser.add_argument("--force", action="store_true", help="Replace an existing output folder (destructive).")
    args = parser.parse_args()
    print(json.dumps(prepare_dataset(args.output, force=args.force), indent=2))

if __name__ == "__main__":
    main()
