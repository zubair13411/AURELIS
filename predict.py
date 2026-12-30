"""Command-line inference using the same ONNX artifact as the live AURELIS app."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from inference import load_session, predict_image

def main() -> None:
    parser = argparse.ArgumentParser(description="Run a research-only AURELIS ONNX prediction.")
    parser.add_argument("image", type=Path, help="Path to a JPG, JPEG, or PNG image")
    args = parser.parse_args()
    try:
        with Image.open(args.image) as opened:
            opened.verify()
        with Image.open(args.image) as opened:
            opened.load()
            image = opened.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        parser.error(f"Could not read image: {exc}")
    result = predict_image(load_session(), image)
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
