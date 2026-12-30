from pathlib import Path
from urllib.request import urlretrieve
import os

import numpy as np
from PIL import Image

MODEL_URL = (
    "https://huggingface.co/zubair13411/AURELIS/"
    "resolve/main/aurelis_resnet18_single.onnx"
)

MODEL_PATH = Path("/tmp/aurelis_resnet18_single.onnx")

IMAGE_SIZE = 224
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_session():
    """Load the ONNX Runtime model, downloading its artifact when necessary."""
    import onnxruntime as ort

    if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size < 1_000_000:
        temp_path = MODEL_PATH.with_suffix(".download")
        try:
            urlretrieve(MODEL_URL, temp_path)
            if temp_path.stat().st_size < 1_000_000:
                raise RuntimeError("Downloaded ONNX model is incomplete.")
            os.replace(temp_path, MODEL_PATH)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(
        str(MODEL_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Convert a PIL image into the model's normalized NCHW float32 tensor."""
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL Image.")
    rgb = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    array = np.asarray(rgb, dtype=np.float32) / 255.0
    array = (array - _MEAN) / _STD
    return np.transpose(array, (2, 0, 1))[None, ...].astype(np.float32)


def predict_probabilities_batch(session, input_batch: np.ndarray) -> np.ndarray:
    """Return stable softmax probabilities for a preprocessed NCHW batch."""
    batch = np.asarray(input_batch, dtype=np.float32)
    if batch.ndim != 4 or batch.shape[1:] != (3, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("input_batch must have shape (N, 3, 224, 224).")
    if batch.shape[0] == 0:
        raise ValueError("input_batch must contain at least one image.")
    input_name = session.get_inputs()[0].name
    try:
        raw_logits = session.run(None, {input_name: batch})[0]
        logits = np.asarray(raw_logits, dtype=np.float64)
        if logits.ndim != 2 or logits.shape[0] != batch.shape[0]:
            raise ValueError("Model output batch dimension does not match the input batch.")
    except Exception:
        # The published AURELIS ONNX artifact may have a fixed batch dimension of 1.
        # Fall back to serial inference so batch inference and occlusion maps still work.
        if batch.shape[0] == 1:
            raise
        try:
            rows = [
                np.asarray(session.run(None, {input_name: sample[None, ...]})[0], dtype=np.float64)
                for sample in batch
            ]
            logits = np.concatenate(rows, axis=0)
        except Exception as serial_error:
            raise RuntimeError(
                "Model rejected batched input and serial fallback also failed."
            ) from serial_error
    if logits.ndim != 2 or logits.shape[0] != batch.shape[0] or logits.shape[1] != len(CLASS_NAMES):
        raise ValueError("Model output shape does not match the configured binary classes.")
    logits -= np.max(logits, axis=1, keepdims=True)
    exp = np.exp(logits)
    denominator = np.sum(exp, axis=1, keepdims=True)
    if not np.all(np.isfinite(denominator)) or np.any(denominator <= 0):
        raise ValueError("Model returned invalid logits.")
    return (exp / denominator).astype(np.float64)


def predict_probabilities(session, image: Image.Image) -> np.ndarray:
    """Return the NORMAL/PNEUMONIA model score vector for one image."""
    return predict_probabilities_batch(session, preprocess_image(image))[0]


def predict_image(session, image: Image.Image) -> dict:
    probabilities = predict_probabilities(session, image)
    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])
    label = "UNCERTAIN — HUMAN REVIEW NEEDED" if confidence < 0.65 else CLASS_NAMES[index]
    return {
        "label": label,
        "confidence": confidence,
        "probabilities": {
            name: float(probabilities[i]) for i, name in enumerate(CLASS_NAMES)
        },
        "message": (
            "Experimental model output only. Not a diagnosis, clinical conclusion, "
            "treatment recommendation, or triage decision."
        ),
    }
