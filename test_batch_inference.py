import csv
import io
import json
import zipfile

import pytest
from PIL import Image

from batch_inference import (
    MAX_BATCH_FILES,
    expand_batch_inputs,
    results_to_csv,
    run_batch_inference,
)


class Upload:
    def __init__(self, name, payload):
        self.name = name
        self._payload = payload

    def getvalue(self):
        return self._payload


def png_bytes(size=(64, 64), color=(120, 120, 120)):
    stream = io.BytesIO()
    Image.new("RGB", size, color).save(stream, format="PNG")
    return stream.getvalue()


def fake_predictor(_session, image):
    assert image.mode == "RGB"
    return {
        "label": "NORMAL",
        "confidence": 0.81,
        "probabilities": {"NORMAL": 0.81, "PNEUMONIA": 0.19},
        "message": "Class scores are available.",
    }


def test_single_image_is_processed_and_returns_result():
    result = run_batch_inference([Upload("sample.png", png_bytes())], object(), fake_predictor)
    assert len(result) == 1
    assert result[0]["status"] == "SUCCESS"
    assert result[0]["prediction"] == "NORMAL"
    assert result[0]["confidence"] == pytest.approx(0.81)
    assert result[0]["probabilities"] == {"NORMAL": 0.81, "PNEUMONIA": 0.19}


def test_zip_archive_processes_multiple_images_without_extracting():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("images/one.png", png_bytes())
        archive.writestr("two.png", png_bytes(color=(80, 80, 80)))
    result = run_batch_inference([Upload("batch.zip", stream.getvalue())], object(), fake_predictor)
    assert len(result) == 2
    assert all(item["status"] == "SUCCESS" for item in result)
    assert {item["image_file"] for item in result} == {"images/one.png", "two.png"}


def test_corrupt_image_is_reported_and_does_not_abort_batch():
    result = run_batch_inference([
        Upload("bad.png", b"not an image"),
        Upload("good.png", png_bytes()),
    ], object(), fake_predictor)
    assert [item["status"] for item in result] == ["ERROR", "SUCCESS"]
    assert "Invalid or unsafe image" in result[0]["error"]


def test_unsupported_zip_member_is_reported():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("notes.txt", "not an image")
    result = run_batch_inference([Upload("archive.zip", stream.getvalue())], object(), fake_predictor)
    assert len(result) == 1
    assert result[0]["status"] == "ERROR"
    assert "Unsupported file type" in result[0]["error"]


def test_invalid_zip_is_reported():
    result = run_batch_inference([Upload("broken.zip", b"not a zip")], object(), fake_predictor)
    assert result[0]["status"] == "ERROR"
    assert "Invalid ZIP archive" in result[0]["error"]


def test_prediction_failure_is_isolated():
    def broken_predictor(_session, _image):
        raise RuntimeError("test prediction failure")

    result = run_batch_inference([
        Upload("bad-model.png", png_bytes()),
        Upload("good.png", png_bytes()),
    ], object(), broken_predictor)
    assert result[0]["status"] == "ERROR"
    assert result[1]["status"] == "ERROR"
    assert "test prediction failure" in result[0]["error"]


def test_invalid_confidence_is_rejected():
    def invalid_predictor(_session, _image):
        return {"label": "NORMAL", "confidence": 1.5}

    result = run_batch_inference([Upload("sample.png", png_bytes())], object(), invalid_predictor)
    assert result[0]["status"] == "ERROR"
    assert "between 0 and 1" in result[0]["error"]


def test_csv_export_includes_success_and_error_rows():
    rows = [
        {
            "source_file": "a.png",
            "image_file": "a.png",
            "status": "SUCCESS",
            "prediction": "NORMAL",
            "confidence": 0.81,
            "probabilities": {"NORMAL": 0.81, "PNEUMONIA": 0.19},
        },
        {"source_file": "b.png", "image_file": "b.png", "status": "ERROR", "error": "corrupt image"},
    ]
    content = results_to_csv(rows).decode("utf-8-sig")
    assert "source_file,image_file,status,prediction,confidence,probabilities,message,error" in content
    exported_rows = list(csv.DictReader(io.StringIO(content)))
    assert json.loads(exported_rows[0]["probabilities"]) == {
        "NORMAL": 0.81,
        "PNEUMONIA": 0.19,
    }
    assert "a.png,a.png,SUCCESS,NORMAL,0.810000" in content
    assert "b.png,b.png,ERROR" in content
    assert "corrupt image" in content


def test_batch_upload_limit_is_enforced():
    uploads = [Upload(f"{index}.png", b"") for index in range(MAX_BATCH_FILES + 1)]
    with pytest.raises(ValueError, match="at most"):
        expand_batch_inputs(uploads)


def test_zip_archive_paths_are_display_sanitized():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("../../outside.png", png_bytes())
    expanded = expand_batch_inputs([Upload("archive.zip", stream.getvalue())])
    assert expanded[0]["image_file"] == "outside.png"


def test_zip_total_uncompressed_size_is_limited(monkeypatch):
    import batch_inference

    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("one.png", b"x" * 1024)
    monkeypatch.setattr(batch_inference, "MAX_UPLOAD_BYTES", len(stream.getvalue()) + 5)
    result = expand_batch_inputs([Upload("archive.zip", stream.getvalue())])
    assert result[0]["error"] == "ZIP expansion would exceed the remaining batch data limit."


def test_csv_export_escapes_spreadsheet_formulas():
    content = results_to_csv([{
        "source_file": "=HYPERLINK(\"https://example.invalid\")",
        "image_file": "=1+1",
        "status": "ERROR",
        "error": "@dangerous",
    }]).decode("utf-8-sig")
    assert "'=HYPERLINK" in content
    assert "'=1+1" in content
    assert "'@dangerous" in content



def test_batch_inference_rejects_probability_vectors_that_do_not_sum_to_one():
    def invalid_predictor(_session, _image):
        return {
            "label": "NORMAL",
            "confidence": 0.8,
            "probabilities": {"NORMAL": 0.8, "PNEUMONIA": 0.3},
        }

    result = run_batch_inference([Upload("sample.png", png_bytes())], object(), invalid_predictor)
    assert result[0]["status"] == "ERROR"
    assert "sum to 1" in result[0]["error"]
