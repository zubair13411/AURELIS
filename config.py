"""Shared configuration for the AURELIS research training pipeline."""
from pathlib import Path

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
DATA_DIR = Path("data/chest_xray")
MODEL_DIR = Path("models")
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
SEED = 42
VAL_FRACTION = 0.15
NUM_WORKERS = 0
HF_DATASET_ID = "hf-vision/chest-xray-pneumonia"
HF_DATASET_REVISION = "c1a67c18df1a52ec332ffc00418f4eaa61a9f2bc"
HF_DATASET_LICENSE = "cc-by-4.0"
