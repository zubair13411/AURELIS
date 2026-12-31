"""Small helpers for safe upload handling and result-to-input binding."""
from __future__ import annotations

import hashlib
from pathlib import PurePosixPath
from typing import Any, Iterable


def uploaded_file_signature(upload: Any) -> tuple[str, str]:
    """Return a stable name/content fingerprint for one uploaded file."""
    name = str(getattr(upload, "name", "upload"))
    getvalue = getattr(upload, "getvalue", None)
    if callable(getvalue):
        payload = getvalue()
    elif isinstance(upload, (bytes, bytearray, memoryview)):
        payload = bytes(upload)
    else:
        raise TypeError("Upload must expose getvalue() or be a bytes-like object.")
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("Uploaded file content must be bytes.")
    return name, hashlib.sha256(bytes(payload)).hexdigest()


def uploaded_files_signature(uploads: Iterable[Any] | None) -> tuple[tuple[str, str], ...]:
    """Fingerprint uploads in their selected order."""
    if uploads is None:
        return ()
    return tuple(uploaded_file_signature(item) for item in uploads)


def safe_upload_suffix(filename: str, allowed_extensions: set[str]) -> str:
    """Return an allow-listed extension without trusting uploaded path components."""
    normalized = str(filename).replace("\\", "/")
    suffix = PurePosixPath(normalized).suffix.lower()
    allowed = {extension.lower() for extension in allowed_extensions}
    if suffix not in allowed:
        raise ValueError("Uploaded filename has an unsupported file extension.")
    return suffix
