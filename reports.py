"""Generate reproducible PDF, CSV, and JSON reports from real experiment data."""
from __future__ import annotations
import csv
import io
import json
import math
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence
from xml.sax.saxutils import escape

REPORT_SCHEMA_VERSION = "1.0"
MAX_REPORT_RECORDS = 1000
MAX_TEXT_LENGTH = 12000

def _json_safe(value: Any, path: str = "root") -> Any:
    """Convert supported values to strict JSON primitives; reject NaN/inf and bytes."""
    if value is None or isinstance(value, (str, bool, int)):
        if isinstance(value, str) and len(value) > MAX_TEXT_LENGTH:
            raise ValueError(f"Text at {path} exceeds the report text limit.")
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite number at {path} cannot be reported.")
        return value
    if hasattr(value, "item") and callable(value.item):
        return _json_safe(value.item(), path)
    if isinstance(value, Mapping):
        converted = {}
        for key, child in value.items():
            if not isinstance(key, (str, int, float, bool)):
                raise TypeError(f"Unsupported report key at {path}: {type(key).__name__}.")
            converted[str(key)] = _json_safe(child, f"{path}.{key}")
        return converted
    if isinstance(value, (list, tuple)):
        return [_json_safe(child, f"{path}[{index}]") for index, child in enumerate(value)]
    raise TypeError(f"Unsupported report value at {path}: {type(value).__name__}.")

def build_research_report(
    *, title: str, experiment_type: str, source: str, summary: Mapping[str, Any],
    metrics: Mapping[str, Any] | None = None, details: Mapping[str, Any] | None = None,
    records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Create a versioned report from caller-supplied, traceable experiment results."""
    for field_name, value in [("title", title), ("experiment_type", experiment_type), ("source", source)]:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string.")
    if not isinstance(summary, Mapping):
        raise TypeError("summary must be a mapping.")
    if metrics is not None and not isinstance(metrics, Mapping):
        raise TypeError("metrics must be a mapping.")
    if details is not None and not isinstance(details, Mapping):
        raise TypeError("details must be a mapping.")
    records = records or []
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise TypeError("records must be a sequence of mappings.")
    if len(records) > MAX_REPORT_RECORDS:
        raise ValueError(f"A report may contain at most {MAX_REPORT_RECORDS} detail records.")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index + 1} must be a mapping.")
    return {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "project": "AURELIS",
        "title": title.strip(),
        "experiment_type": experiment_type.strip(),
        "source": source.strip(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": _json_safe(summary, "summary"),
        "metrics": _json_safe(metrics or {}, "metrics"),
        "details": _json_safe(details or {}, "details"),
        "records": _json_safe(list(records), "records"),
        "report_context": (
            "AURELIS research prototype; results describe the named model, dataset, split and "
            "experiment configuration recorded in this report."
        ),
    }

def _flatten(section: str, value: Any, prefix: str = "") -> list[tuple[str, str, Any]]:
    rows: list[tuple[str, str, Any]] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            rows.extend(_flatten(section, child, next_prefix))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            rows.extend(_flatten(section, child, f"{prefix}[{index}]"))
    else:
        rows.append((section, prefix or "value", value))
    return rows

def _csv_safe(value: Any) -> Any:
    if isinstance(value, str) and value.lstrip("\ufeff\t\r\n ").startswith(("=", "+", "-", "@")):
        return "'" + value
    return value

def report_to_csv(report: Mapping[str, Any]) -> bytes:
    """Serialize report metadata and per-record detail values to UTF-8 CSV."""
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=["section", "field", "value"])
    writer.writeheader()
    for section in ("summary", "metrics", "details"):
        for section_name, field, value in _flatten(section, report.get(section, {})):
            writer.writerow({"section": section_name, "field": field, "value": _csv_safe(value)})
    for index, record in enumerate(report.get("records", []), start=1):
        for _, field, value in _flatten(f"record_{index}", record):
            writer.writerow({"section": f"record_{index}", "field": field, "value": _csv_safe(value)})
    for metadata_field in ("report_schema_version", "project", "title", "experiment_type", "source", "generated_at", "report_context"):
        writer.writerow({
            "section": "metadata",
            "field": metadata_field,
            "value": _csv_safe(report.get(metadata_field, "")),
        })
    return output.getvalue().encode("utf-8-sig")

def report_to_pdf(report: Mapping[str, Any]) -> bytes:
    """Render a readable PDF report using ReportLab."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    except ImportError as exc:
        raise RuntimeError("PDF export requires ReportLab. Install the reportlab dependency.") from exc
    output = io.BytesIO()
    document = SimpleDocTemplate(
        output, pagesize=A4, rightMargin=17 * mm, leftMargin=17 * mm,
        topMargin=16 * mm, bottomMargin=16 * mm,
        title=str(report.get("title", "AURELIS Research Report")), author="AURELIS",
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], alignment=TA_CENTER, spaceAfter=10))
    styles.add(ParagraphStyle(name="SmallCell", parent=styles["BodyText"], fontSize=8, leading=10, wordWrap="CJK"))
    story = [
        Paragraph(escape(str(report.get("project", "AURELIS"))), styles["Heading2"]),
        Paragraph(escape(str(report.get("title", "Research Report"))), styles["ReportTitle"]),
        Paragraph(f"Experiment type: {escape(str(report.get('experiment_type', '')))}", styles["BodyText"]),
        Paragraph(f"Source: {escape(str(report.get('source', '')))}", styles["BodyText"]),
        Paragraph(f"Generated: {escape(str(report.get('generated_at', '')))}", styles["BodyText"]),
        Spacer(1, 8),
    ]
    rows = [["Section", "Field", "Value"]]
    for section in ("summary", "metrics", "details"):
        for _, field, value in _flatten(section, report.get(section, {})):
            rows.append([
                Paragraph(escape(section), styles["SmallCell"]),
                Paragraph(escape(str(field)), styles["SmallCell"]),
                Paragraph(escape(str(value)), styles["SmallCell"]),
            ])
    if len(rows) == 1:
        rows.append(["report", "content", "No summary metrics supplied."])
    table = Table(rows, colWidths=[28 * mm, 55 * mm, 95 * mm], repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263445")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#9AA6B2")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F5F8")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.extend([Paragraph("Summary and metrics", styles["Heading2"]), table])
    records = report.get("records", [])
    if records:
        story.extend([Spacer(1, 12), Paragraph(f"Experiment records ({len(records)})", styles["Heading2"])])
        record_rows = [["Record", "Field", "Value"]]
        for index, record in enumerate(records[:200], start=1):
            for _, field, value in _flatten("record", record):
                record_rows.append([
                    Paragraph(str(index), styles["SmallCell"]),
                    Paragraph(escape(str(field)), styles["SmallCell"]),
                    Paragraph(escape(str(value)), styles["SmallCell"]),
                ])
        record_table = Table(record_rows, colWidths=[20 * mm, 55 * mm, 103 * mm], repeatRows=1, hAlign="LEFT")
        record_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263445")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#9AA6B2")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
        ]))
        story.append(record_table)
        if len(records) > 200:
            story.append(Paragraph("PDF shows the first 200 detail records; the JSON and CSV exports contain the full report records.", styles["Italic"]))
    story.extend([
        Spacer(1, 14),
        Paragraph("About this report", styles["Heading2"]),
        Paragraph(
            "This document summarizes model outputs and evaluation metrics for the dataset, "
            "split and configuration listed above. Probability values describe the model's "
            "scores for the supplied images.",
            styles["BodyText"],
        ),
        Paragraph(escape(str(report.get("report_context", ""))), styles["BodyText"]),
    ])
    document.build(story)
    result = output.getvalue()
    if not result.startswith(b"%PDF-"):
        raise RuntimeError("PDF generation did not produce a valid PDF header.")
    return result

def create_report_bundle(report: Mapping[str, Any]) -> dict[str, bytes]:
    """Create PDF, CSV, and JSON exports from exactly the same report object."""
    safe_report = _json_safe(report, "report")
    json_bytes = json.dumps(safe_report, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    csv_bytes = report_to_csv(safe_report)
    pdf_bytes = report_to_pdf(safe_report)
    return {"pdf": pdf_bytes, "csv": csv_bytes, "json": json_bytes}
