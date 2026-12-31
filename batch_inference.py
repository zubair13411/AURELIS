"""Safe, in-memory batch inference helpers for the AURELIS research prototype.

This module deliberately does not persist uploaded images or extract ZIP members
onto disk. It is an educational/research utility, not a clinical decision tool.
"""

from __future__ import annotations

import csv
import io
import json
import math
import warnings
import zipfile
from pathlib import PurePosixPath
from typing import Any, Callable, Iterable, Mapping, Sequence

from PIL import Image, UnidentifiedImageError

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_BATCH_FILES = 100
MAX_ARCHIVE_MEMBERS = 100
MAX_FILE_BYTES = 12 * 1024 * 1024
MAX_ARCHIVE_BYTES = 80 * 1024 * 1024
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
CSV_FIELDS = (
    "source_file",
    "image_file",
    "status",
    "prediction",
    "confidence",
    "probabilities",
    "message",
    "error",
)


def _read_upload(upload: Any) -> tuple[str, bytes]:
    """Read Streamlit UploadedFile, bytes, or a seekable file-like object."""
    name = str(getattr(upload, "name", "upload"))
    if isinstance(upload, (bytes, bytearray, memoryview)):
        return name, bytes(upload)
    getvalue = getattr(upload, "getvalue", None)
    if callable(getvalue):
        payload = getvalue()
    else:
        read = getattr(upload, "read", None)
        if not callable(read):
            raise TypeError("Upload must be bytes or a file-like object.")
        position = None
        tell = getattr(upload, "tell", None)
        seek = getattr(upload, "seek", None)
        if callable(tell) and callable(seek):
            try:
                position = tell()
                seek(0)
            except (OSError, ValueError):
                position = None
        payload = read()
        if position is not None:
            try:
                seek(position)
            except (OSError, ValueError):
                pass
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("Upload did not provide a byte payload.")
    return name, bytes(payload)


def _row(
    source_file: str,
    image_file: str,
    *,
    status: str = "ERROR",
    prediction: str = "",
    confidence: float | None = None,
    probabilities: Mapping[str, float] | None = None,
    message: str = "",
    error: str = "",
) -> dict[str, Any]:
    return {
        "source_file": source_file,
        "image_file": image_file,
        "status": status,
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": dict(probabilities or {}),
        "message": message,
        "error": error,
    }


def _candidate(source_file: str, image_file: str, payload: bytes) -> dict[str, Any]:
    return {
        "source_file": source_file,
        "image_file": image_file,
        "payload": payload,
        "error": "",
    }


def _expand_archive(
    source_name: str,
    archive_payload: bytes,
    max_uncompressed_bytes: int = MAX_UPLOAD_BYTES,
) -> list[dict[str, Any]]:
    """Read supported image members without extracting archive paths."""
    candidates: list[dict[str, Any]] = []
    try:
        with zipfile.ZipFile(io.BytesIO(archive_payload)) as archive:
            members = [info for info in archive.infolist() if not info.is_dir()]
            if len(members) > MAX_ARCHIVE_MEMBERS:
                return [{
                    "source_file": source_name,
                    "image_file": "",
                    "payload": b"",
                    "error": f"ZIP contains more than {MAX_ARCHIVE_MEMBERS} files.",
                }]

            total_uncompressed = sum(info.file_size for info in members)
            if total_uncompressed > MAX_ARCHIVE_BYTES:
                return [{
                    "source_file": source_name,
                    "image_file": "",
                    "payload": b"",
                    "error": "ZIP exceeds the total uncompressed size limit.",
                }]
            if total_uncompressed > max_uncompressed_bytes:
                return [{
                    "source_file": source_name,
                    "image_file": "",
                    "payload": b"",
                    "error": "ZIP expansion would exceed the remaining batch data limit.",
                }]

            for info in members:
                archive_path = PurePosixPath(info.filename.replace("\\", "/"))
                safe_display_name = "/".join(
                    part for part in archive_path.parts if part not in {"", ".", "..", "/"}
                ) or "unnamed-file"
                suffix = PurePosixPath(safe_display_name).suffix.lower()
                mode = (info.external_attr >> 16) & 0o170000
                if mode == 0o120000:
                    candidates.append({
                        "source_file": source_name,
                        "image_file": safe_display_name,
                        "payload": b"",
                        "error": "Symbolic-link entries are not accepted.",
                    })
                    continue
                if suffix not in ALLOWED_IMAGE_EXTENSIONS:
                    candidates.append({
                        "source_file": source_name,
                        "image_file": safe_display_name,
                        "payload": b"",
                        "error": "Unsupported file type inside ZIP; only JPG, JPEG, and PNG are accepted.",
                    })
                    continue
                if info.file_size > MAX_FILE_BYTES:
                    candidates.append({
                        "source_file": source_name,
                        "image_file": safe_display_name,
                        "payload": b"",
                        "error": "Image exceeds the per-file size limit.",
                    })
                    continue
                if info.file_size and info.compress_size == 0:
                    candidates.append({
                        "source_file": source_name,
                        "image_file": safe_display_name,
                        "payload": b"",
                        "error": "ZIP member has an invalid compressed size.",
                    })
                    continue
                if info.compress_size and info.file_size / info.compress_size > 200:
                    candidates.append({
                        "source_file": source_name,
                        "image_file": safe_display_name,
                        "payload": b"",
                        "error": "ZIP member compression ratio exceeds the safety limit.",
                    })
                    continue
                try:
                    member_payload = archive.read(info)
                    if len(member_payload) != info.file_size:
                        raise ValueError("ZIP member size does not match its directory entry.")
                    candidates.append(_candidate(source_name, safe_display_name, member_payload))
                except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
                    candidates.append({
                        "source_file": source_name,
                        "image_file": safe_display_name,
                        "payload": b"",
                        "error": f"Unable to read ZIP member: {exc}",
                    })
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        return [{
            "source_file": source_name,
            "image_file": "",
            "payload": b"",
            "error": f"Invalid ZIP archive: {exc}",
        }]
    return candidates or [{
        "source_file": source_name,
        "image_file": "",
        "payload": b"",
        "error": "ZIP archive contains no supported image files.",
    }]


def expand_batch_inputs(uploads: Sequence[Any]) -> list[dict[str, Any]]:
    """Expand image uploads and ZIP files into safe in-memory image candidates."""
    if not uploads:
        return []
    if len(uploads) > MAX_BATCH_FILES:
        raise ValueError(f"A batch may contain at most {MAX_BATCH_FILES} uploaded files.")

    candidates: list[dict[str, Any]] = []
    total_upload_bytes = 0
    total_expanded_bytes = 0
    for upload in uploads:
        try:
            source_name, payload = _read_upload(upload)
        except (OSError, TypeError, ValueError) as exc:
            candidates.append({
                "source_file": str(getattr(upload, "name", "upload")),
                "image_file": "",
                "payload": b"",
                "error": f"Unable to read uploaded file: {exc}",
            })
            continue

        total_upload_bytes += len(payload)
        if total_upload_bytes > MAX_UPLOAD_BYTES:
            candidates.append({
                "source_file": source_name,
                "image_file": "",
                "payload": b"",
                "error": "Combined uploaded size exceeds the batch upload limit.",
            })
            break

        suffix = PurePosixPath(source_name.replace("\\", "/")).suffix.lower()
        if suffix == ".zip":
            expanded = _expand_archive(
                source_name, payload, MAX_UPLOAD_BYTES - total_expanded_bytes
            )
            candidates.extend(expanded)
            total_expanded_bytes += sum(len(item["payload"]) for item in expanded)
        elif suffix in ALLOWED_IMAGE_EXTENSIONS:
            if len(payload) > MAX_FILE_BYTES:
                candidates.append({
                    "source_file": source_name,
                    "image_file": source_name,
                    "payload": b"",
                    "error": "Image exceeds the per-file size limit.",
                })
            else:
                candidates.append(_candidate(source_name, source_name, payload))
                total_expanded_bytes += len(payload)
        else:
            candidates.append({
                "source_file": source_name,
                "image_file": source_name,
                "payload": b"",
                "error": "Unsupported file type; only JPG, JPEG, PNG, and ZIP are accepted.",
            })

        if len(candidates) > MAX_BATCH_FILES:
            return [{
                "source_file": "batch",
                "image_file": "",
                "payload": b"",
                "error": f"Expanded batch exceeds the {MAX_BATCH_FILES}-image processing limit.",
            }]

    return candidates


def _decode_image(payload: bytes) -> Image.Image:
    """Validate an image payload and return a detached RGB image."""
    if not payload:
        raise ValueError("File is empty.")
    if len(payload) > MAX_FILE_BYTES:
        raise ValueError("Image exceeds the per-file size limit.")

    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            with Image.open(io.BytesIO(payload)) as probe:
                probe.verify()
            with Image.open(io.BytesIO(payload)) as source:
                width, height = source.size
                if width < 32 or height < 32:
                    raise ValueError("Image dimensions must be at least 32 × 32 pixels.")
                if width * height > MAX_IMAGE_PIXELS:
                    raise ValueError("Image exceeds the maximum pixel limit.")
                source.load()
                return source.convert("RGB")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
                Image.DecompressionBombWarning) as exc:
            raise ValueError(f"Invalid or unsafe image: {exc}") from exc


def run_batch_inference(
    uploads: Sequence[Any],
    session: Any,
    predictor: Callable[[Any, Image.Image], Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Run independent research predictions and keep per-image failures isolated."""
    if predictor is None:
        from inference import predict_image
        predictor = predict_image

    candidates = expand_batch_inputs(uploads)
    results: list[dict[str, Any]] = []
    for item in candidates:
        source_file = item["source_file"]
        image_file = item["image_file"]
        if item["error"]:
            results.append(_row(source_file, image_file, error=item["error"]))
            continue
        try:
            image = _decode_image(item["payload"])
            prediction = dict(predictor(session, image))
            label = str(prediction.get("label", "")).strip()
            confidence = float(prediction.get("confidence"))
            probabilities = prediction.get("probabilities") or {}
            if not isinstance(probabilities, Mapping):
                raise ValueError("Prediction probabilities must be a class-to-score mapping.")
            normalized_probabilities = {}
            for class_name, raw_score in probabilities.items():
                score = float(raw_score)
                if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                    raise ValueError("Every class probability must be finite and between 0 and 1.")
                normalized_probabilities[str(class_name)] = score
            if normalized_probabilities and not math.isclose(
                sum(normalized_probabilities.values()), 1.0, rel_tol=0.0, abs_tol=1e-5
            ):
                raise ValueError("Class probabilities must sum to 1.")
            if not label:
                raise ValueError("Prediction did not contain a label.")
            if not 0.0 <= confidence <= 1.0:
                raise ValueError("Prediction confidence must be between 0 and 1.")
            results.append(_row(
                source_file,
                image_file,
                status="SUCCESS",
                prediction=label,
                confidence=confidence,
                probabilities=normalized_probabilities,
                message=str(prediction.get("message", "")),
            ))
        except Exception as exc:  # isolate failure to this image; continue the batch
            results.append(_row(
                source_file,
                image_file,
                error=f"{type(exc).__name__}: {exc}",
            ))
    return results


def _spreadsheet_safe(value: Any) -> Any:
    """Prevent untrusted text from being interpreted as a spreadsheet formula."""
    if not isinstance(value, str):
        return value
    candidate = value.lstrip("\ufeff\t\r\n ")
    if candidate.startswith(("=", "+", "-", "@")):
        return "\'" + value
    return value


def results_to_csv(results: Iterable[Mapping[str, Any]]) -> bytes:
    """Serialize batch results to UTF-8 CSV for Streamlit download."""
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    for result in results:
        normalized = {field: result.get(field, "") for field in CSV_FIELDS}
        confidence = normalized.get("confidence")
        if confidence not in (None, ""):
            normalized["confidence"] = f"{float(confidence):.6f}"
        normalized["probabilities"] = json.dumps(
            normalized.get("probabilities") or {}, sort_keys=True, ensure_ascii=False
        )
        writer.writerow({key: _spreadsheet_safe(value) for key, value in normalized.items()})
    return output.getvalue().encode("utf-8-sig")
