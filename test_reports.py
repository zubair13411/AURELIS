import csv
import io
import json
import pytest
from pypdf import PdfReader
from reports import build_research_report, create_report_bundle, report_to_csv

def sample_report():
    return build_research_report(
        title="AURELIS benchmark report",
        experiment_type="independent_model_benchmark",
        source="final_metrics.json",
        summary={"model": "ResNet-18", "test_images": 624},
        metrics={"accuracy": 0.830128, "specificity": 0.568376},
        details={"warning": "Research benchmark only."},
        records=[{"class": "NORMAL", "false_positive": 101}],
    )

def test_report_payload_has_a_timestamp_and_traceable_source():
    report = sample_report()
    assert report["project"] == "AURELIS" and report["source"] == "final_metrics.json"
    assert report["generated_at"].endswith("+00:00")
    assert report["summary"]["test_images"] == 624
    assert "AURELIS research prototype" in report["report_context"]

def test_bundle_creates_pdf_csv_and_json_from_same_data():
    bundle = create_report_bundle(sample_report())
    assert set(bundle) == {"pdf", "csv", "json"} and bundle["pdf"].startswith(b"%PDF-")
    parsed = json.loads(bundle["json"].decode("utf-8"))
    assert parsed["metrics"]["accuracy"] == pytest.approx(0.830128)
    rows = list(csv.DictReader(io.StringIO(bundle["csv"].decode("utf-8-sig"))))
    assert any(row["field"] == "accuracy" and row["value"] == "0.830128" for row in rows)
    assert any(row["field"] == "false_positive" and row["value"] == "101" for row in rows)

def test_pdf_is_parseable_and_contains_report_text():
    reader = PdfReader(io.BytesIO(create_report_bundle(sample_report())["pdf"]))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "AURELIS benchmark report" in text and "About this report" in text
    assert "No diagnosis" not in text

def test_report_builder_rejects_nonfinite_values():
    with pytest.raises(ValueError):
        build_research_report(title="bad", experiment_type="test", source="input.csv", summary={"score": float("nan")})

def test_report_builder_rejects_unsupported_values():
    with pytest.raises(TypeError):
        build_research_report(title="bad", experiment_type="test", source="input.csv", summary={"raw": object()})

def test_report_builder_enforces_record_limit():
    with pytest.raises(ValueError):
        build_research_report(title="big", experiment_type="test", source="input.csv", summary={}, records=[{}] * 1001)

def test_csv_escapes_spreadsheet_formulas():
    report = build_research_report(title="=unsafe", experiment_type="test", source="input.csv", summary={"label": "=1+1"})
    assert "'=1+1" in report_to_csv(report).decode("utf-8-sig")


def test_csv_export_includes_full_report_provenance():
    rows = list(csv.DictReader(io.StringIO(report_to_csv(sample_report()).decode("utf-8-sig"))))
    metadata = {row["field"]: row["value"] for row in rows if row["section"] == "metadata"}
    assert metadata["report_schema_version"] == "1.0"
    assert metadata["project"] == "AURELIS"
    assert metadata["title"] == "AURELIS benchmark report"
    assert metadata["experiment_type"] == "independent_model_benchmark"
    assert metadata["source"] == "final_metrics.json"
    assert metadata["generated_at"].endswith("+00:00")
    assert "AURELIS research prototype" in metadata["report_context"]
