"""Read-only AURELIS demo backed by attributed public chest X-ray samples."""
from __future__ import annotations

import hashlib
import io
import json
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from result_explanations import (
    explain_batch_results,
    explain_calibration,
    explain_occlusion,
    explain_probabilities,
)
from literature_context import render_live_literature_context

DATASET_ID = "hf-vision/chest-xray-pneumonia"
DATASET_URL = "https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia"
DATASET_API_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=hf-vision%2Fchest-xray-pneumonia"
    "&config=default&split=validation&offset=0&length=16"
)
DATASET_CITATION = (
    "Kermany, D., Zhang, K., & Goldbaum, M. (2018). Labeled Optical Coherence "
    "Tomography (OCT) and Chest X-Ray Images for Classification. Mendeley Data, V2. "
    "https://doi.org/10.17632/rscbjbr9sj.2"
)
DATASET_LICENSE = "CC BY 4.0"
CLASS_NAMES = ("NORMAL", "PNEUMONIA")
DEMO_CASE_IDS = (0, 7, 8)
DEMO_PAGES = (
    ("overview", "Overview"),
    ("image", "Image analysis"),
    ("explainability", "Explainability"),
    ("calibration", "Calibration"),
    ("reports", "Reports"),
    ("vit", "ViT inference"),
    ("foundation", "Foundation"),
)


def _download_image(url: str) -> bytes:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "datasets-server.huggingface.co":
        raise ValueError("The dataset returned an unexpected image host.")
    request = Request(url, headers={"User-Agent": "AURELIS-public-demo/1.0"})
    with urlopen(request, timeout=20) as response:
        length = response.headers.get("Content-Length")
        if length and int(length) > 8 * 1024 * 1024:
            raise ValueError("A demo image is larger than the 8 MB limit.")
        payload = response.read(8 * 1024 * 1024 + 1)
    if not payload or len(payload) > 8 * 1024 * 1024:
        raise ValueError("A demo image is empty or larger than the 8 MB limit.")
    try:
        with Image.open(io.BytesIO(payload)) as image:
            image.verify()
        with Image.open(io.BytesIO(payload)) as image:
            image.load()
            if image.width > 5000 or image.height > 5000:
                raise ValueError("A demo image exceeds the dimension limit.")
    except (OSError, UnidentifiedImageError) as error:
        raise ValueError("The public dataset returned an unreadable image.") from error
    return payload


@st.cache_data(ttl=21600, show_spinner=False)
def _load_validation_rows() -> list[dict]:
    request = Request(DATASET_API_URL, headers={"User-Agent": "AURELIS-public-demo/1.0"})
    with urlopen(request, timeout=20) as response:
        payload = json.loads(response.read(2 * 1024 * 1024).decode("utf-8"))
    rows = payload.get("rows")
    if not isinstance(rows, list) or len(rows) != 16:
        raise RuntimeError("The public validation split did not return the expected 16 rows.")
    normalized = []
    for entry in rows:
        row = entry.get("row", {})
        image = row.get("image") or {}
        label = row.get("label")
        index = entry.get("row_idx")
        if not isinstance(index, int) or label not in (0, 1):
            raise ValueError("The public dataset returned an unsupported row or class.")
        source_url = image.get("src")
        if not isinstance(source_url, str) or not source_url:
            raise RuntimeError("A validation row did not include an image URL.")
        normalized.append({
            "index": index,
            "label_id": int(label),
            "label": CLASS_NAMES[int(label)],
            "image_url": source_url,
        })
    return normalized


def _materialize_rows(rows: list[dict]) -> list[dict]:
    cases = []
    for row in rows:
        image_bytes = _download_image(row["image_url"])
        with Image.open(io.BytesIO(image_bytes)) as image:
            width, height = image.size
        cases.append({
            "case_id": f"VAL-{row['index'] + 1:03d}",
            "index": row["index"],
            "label_id": row["label_id"],
            "label": row["label"],
            "image_bytes": image_bytes,
            "image_width": width,
            "image_height": height,
            "sha256": hashlib.sha256(image_bytes).hexdigest(),
        })
    return cases


@st.cache_data(ttl=21600, show_spinner=False)
def load_demo_cases() -> list[dict]:
    """Load three curated images from the dataset's public validation split."""
    rows = _load_validation_rows()
    row_map = {row["index"]: row for row in rows}
    if any(index not in row_map for index in DEMO_CASE_IDS):
        raise RuntimeError("A curated sample was not present in the validation split.")
    return _materialize_rows([row_map[index] for index in DEMO_CASE_IDS])


@st.cache_data(ttl=21600, show_spinner=False)
def load_calibration_cases() -> list[dict]:
    """Load all 16 labelled validation images for the small calibration walkthrough."""
    return _materialize_rows(_load_validation_rows())


def _as_image(case: dict) -> Image.Image:
    with Image.open(io.BytesIO(case["image_bytes"])) as image:
        image.load()
        return image.convert("RGB")


def _predictions_for_cases(cases: list[dict], get_model_session) -> list[dict]:
    """Run the actual deployed ResNet-18 ONNX model and cache results per visitor session."""
    signature = tuple((case["case_id"], case["sha256"]) for case in cases)
    digest = hashlib.sha256(repr(signature).encode("utf-8")).hexdigest()
    state_key = f"aurelis_demo_predictions_{digest}"
    cached = st.session_state.get(state_key)
    if cached is not None:
        return cached

    from inference import CLASS_NAMES as MODEL_CLASSES, predict_image

    if tuple(MODEL_CLASSES) != CLASS_NAMES:
        raise RuntimeError("The deployed model class order differs from the public dataset.")
    session = get_model_session()
    results = []
    for case in cases:
        prediction = predict_image(session, _as_image(case))
        probabilities = prediction.get("probabilities", {})
        if set(probabilities) != set(CLASS_NAMES):
            raise RuntimeError("The ONNX model returned an unexpected probability vector.")
        highest = max(CLASS_NAMES, key=lambda name: float(probabilities[name]))
        results.append({
            "case_id": case["case_id"],
            "ground_truth": case["label"],
            "model_output": prediction["label"],
            "predicted_class": highest,
            "confidence": float(prediction["confidence"]),
            "probabilities": {name: float(probabilities[name]) for name in CLASS_NAMES},
            "probability_pneumonia": float(probabilities["PNEUMONIA"]),
        })
    st.session_state[state_key] = results
    return results


def _prediction_map(cases: list[dict], predictions: list[dict]) -> dict[str, dict]:
    return {case["case_id"]: result for case, result in zip(cases, predictions)}


def _render_cases(cases: list[dict], results: dict[str, dict] | None = None) -> None:
    columns = st.columns(len(cases), gap="medium")
    for column, case in zip(columns, cases):
        with column:
            st.image(
                _as_image(case),
                caption=f"{case['case_id']} · Dataset label: {case['label']}",
                use_container_width=True,
            )
            st.caption(f"Public validation image · {case['image_width']} × {case['image_height']}")
            if results and case["case_id"] in results:
                result = results[case["case_id"]]
                st.markdown(f"**Model output:** {result['model_output']}")
                st.metric("Top class score", f"{result['confidence']:.1%}")
                st.caption(f"P(PNEUMONIA): {result['probability_pneumonia']:.1%}")
                st.caption(
                    "Confidence is the highest class probability; P(PNEUMONIA) is the model's "
                    "specific score for the pneumonia class."
                )
                with st.expander("Detailed result explanation"):
                    explanation = explain_probabilities(
                        result["probabilities"], reported_label=result["model_output"]
                    )
                    st.markdown("**How the model ranked this image**")
                    for paragraph in explanation["paragraphs"]:
                        st.write(paragraph)
                    match_text = (
                        "The model's highest-scoring class matches the source dataset label."
                        if explanation["top_class"] == case["label"]
                        else "The model's highest-scoring class differs from the source dataset label."
                    )
                    st.write(
                        f"Source label: {case['label']}. Highest-scoring model class: "
                        f"{explanation['top_class']}. {match_text}"
                    )


_RESEARCH_PREVIEW_COPY = (
    "AURELIS research prototype · sample images, class probabilities and sensitivity maps "
    "illustrate how the deployed model processes public data."
)


def _attribution() -> None:
    st.markdown(
        f"**Dataset:** [{DATASET_ID}]({DATASET_URL}) · **License:** {DATASET_LICENSE}  \n"
        f"**Citation:** {DATASET_CITATION}"
    )


def _render_overview(get_model_session) -> None:
    st.markdown(
        '<div class="aurelis-demo-kicker">PUBLIC RESEARCH PREVIEW / 00</div>'
        '<h1 class="aurelis-demo-title">Explore AURELIS.</h1>'
        '<p class="aurelis-demo-lead">Real sample images, actual model inference, '
        'explainability, calibration and exportable reports — no upload required.</p>',
        unsafe_allow_html=True,
    )
    with st.spinner("Loading public X-ray samples and running the AURELIS model..."):
        cases = load_demo_cases()
        predictions = _predictions_for_cases(cases, get_model_session)
    st.markdown(
        '<div class="aurelis-demo-section"><small>SELECTED PUBLIC EXAMPLES</small>'
        '<h2>Three real cases. One consistent workflow.</h2></div>',
        unsafe_allow_html=True,
    )
    _render_cases(cases, _prediction_map(cases, predictions))
    for class_name in sorted({item["predicted_class"] for item in predictions}):
        render_live_literature_context(class_name)
    st.divider()
    st.markdown(
        '<div class="aurelis-demo-section"><small>THE SIX WORKSPACES</small>'
        '<h2>Explore each capability separately.</h2></div>',
        unsafe_allow_html=True,
    )
    cards = [
        ("01", "Image analysis", "Three real X-rays, source labels, predictions and batch summary."),
        ("02", "Explainability", "A computed occlusion map and overlay for a public image."),
        ("03", "Calibration lab", "Real model scores from the 16-image validation subset."),
        ("04", "Research reports", "PDF, CSV and JSON files built from the demo experiment."),
        ("05", "Offline ViT inference", "A clear preview of the verified-artifact requirements and availability."),
        ("06", "Foundation research", "The actual MAE/DINO training, validation and comparison pipeline."),
    ]
    for start in range(0, len(cards), 3):
        columns = st.columns(3, gap="medium")
        for column, (index, title, description) in zip(columns, cards[start:start + 3]):
            with column:
                st.markdown(
                    '<article class="aurelis-demo-card">'
                    f'<small>{index}</small><h3>{title}</h3><p>{description}</p></article>',
                    unsafe_allow_html=True,
                )
    st.markdown(
        '<div class="aurelis-demo-method"><small>HOW THE DEMO WORKS</small>'
        '<p><b>Public sample image</b> → <b>Published AURELIS model</b> → '
        '<b>Computed model output</b> → <b>Research analysis</b> → <b>Report export</b></p>'
        '<span>Each displayed prediction is generated by the deployed AURELIS ONNX model from its corresponding public sample image.</span></div>',
        unsafe_allow_html=True,
    )
    _attribution()


def _render_image_page(get_model_session) -> None:
    st.title("Image analysis")
    st.caption("Explore real public chest X-rays and their actual AURELIS model outputs.")
    with st.spinner("Running the deployed model on the three public samples..."):
        cases = load_demo_cases()
        predictions = _predictions_for_cases(cases, get_model_session)
    result_map = _prediction_map(cases, predictions)
    _render_cases(cases, result_map)
    st.subheader("Batch summary")
    batch_rows = [
        {
            "status": "SUCCESS",
            "prediction": item["model_output"],
            "confidence": item["confidence"],
            "probabilities": item["probabilities"],
        }
        for item in predictions
    ]
    for paragraph in explain_batch_results(batch_rows)["paragraphs"]:
        st.write(paragraph)
    for class_name in sorted({item["predicted_class"] for item in predictions}):
        render_live_literature_context(class_name)
    st.dataframe(pd.DataFrame([
        {
            "Sample": item["case_id"],
            "Dataset label": item["ground_truth"],
            "Model output": item["model_output"],
            "Highest-scoring class": item["predicted_class"],
            "Confidence": item["confidence"],
            "P(PNEUMONIA)": item["probability_pneumonia"],
        }
        for item in predictions
    ]), use_container_width=True, hide_index=True)
    _attribution()


def _render_explainability_page(get_model_session) -> None:
    st.title("Explainability")
    st.caption("Occlusion sensitivity calculated from a real public sample and the published model.")
    cases = load_demo_cases()
    case_map = {case["case_id"]: case for case in cases}
    case_id = st.selectbox("Public sample", list(case_map), key="aurelis_demo_xai_case")
    case = case_map[case_id]
    prediction = _predictions_for_cases([case], get_model_session)[0]
    st.markdown(
        f"**Dataset label:** {case['label']} · **Model output:** {prediction['model_output']} · "
        f"**Model confidence:** {prediction['confidence']:.1%}"
    )
    state_key = "aurelis_demo_xai_" + case["sha256"]
    explanation = st.session_state.get(state_key)
    if explanation is None:
        from explainability import compute_occlusion_explanation
        with st.spinner("Computing the occlusion sensitivity map..."):
            explanation = compute_occlusion_explanation(
                get_model_session(), _as_image(case),
                patch_size=48, stride=32, batch_size=16,
            )
        st.session_state[state_key] = explanation
    left, right = st.columns(2, gap="large")
    with left:
        st.image(_as_image(case), caption="Original public X-ray", use_container_width=True)
    with right:
        st.image(explanation["heatmap_image"], caption="Computed sensitivity heatmap", use_container_width=True)
    st.image(
        explanation["overlay_image"],
        caption="Computed occlusion overlay",
        use_container_width=True,
    )
    st.caption(
        f"{explanation['patches_evaluated']} patches evaluated · "
        f"Patch size {explanation['patch_size']} px · Stride {explanation['stride']} px."
    )
    st.subheader("Detailed heatmap interpretation")
    for paragraph in explain_occlusion(explanation)["paragraphs"]:
        st.write(paragraph)
    render_live_literature_context(explanation["target_class"])


def _calibration_bundle(get_model_session):
    cases = load_calibration_cases()
    predictions = _predictions_for_cases(cases, get_model_session)
    from calibration import calculate_calibration, threshold_sweep
    labels = [int(case["label_id"]) for case in cases]
    probabilities = [item["probability_pneumonia"] for item in predictions]
    report = calculate_calibration(labels, probabilities, n_bins=5, threshold=0.5)
    sweep = threshold_sweep(labels, probabilities)
    return cases, predictions, report, sweep


def _render_calibration_page(get_model_session) -> None:
    st.title("Calibration lab")
    st.caption("Actual model scores measured against the labels of all 16 public validation images.")
    with st.spinner("Running the model on the 16-image validation subset..."):
        cases, predictions, report, sweep = _calibration_bundle(get_model_session)
    cols = st.columns(4)
    cols[0].metric("Observations", report["n"])
    cols[1].metric("Brier score", f"{report['brier_score']:.4f}")
    cols[2].metric("Expected calibration error", f"{report['ece']:.4f}")
    cols[3].metric("Threshold", f"{report['threshold']:.2f}")
    st.caption(
        "The reliability diagram compares each probability bin's mean predicted P(PNEUMONIA) "
        "with its observed pneumonia frequency; bubble size shows the number of samples. "
        "This walkthrough uses 16 labelled public validation images."
    )
    bins = [item for item in report["reliability_bins"] if item["count"]]
    if bins:
        frame = pd.DataFrame([
            {
                "Mean predicted probability": item["mean_probability"],
                "Observed positive frequency": item["observed_frequency"],
                "Observations": item["count"],
            }
            for item in bins
        ])
        st.subheader("Reliability diagram")
        st.scatter_chart(
            frame, x="Mean predicted probability",
            y="Observed positive frequency", size="Observations",
        )
        st.dataframe(frame, use_container_width=True, hide_index=True)
    metrics = report["threshold_metrics"]
    st.subheader("Threshold metrics at 0.50")
    columns = st.columns(4)
    columns[0].metric("Accuracy", f"{metrics['accuracy']:.1%}")
    columns[1].metric("Precision", f"{metrics['precision']:.1%}")
    columns[2].metric("Recall", f"{metrics['recall']:.1%}")
    columns[3].metric("Specificity", f"{metrics['specificity']:.1%}")
    with st.expander("All sample labels and model scores"):
        st.dataframe(pd.DataFrame([
            {
                "Sample": case["case_id"],
                "Dataset label": case["label"],
                "Model output": result["model_output"],
                "P(PNEUMONIA)": result["probability_pneumonia"],
            }
            for case, result in zip(cases, predictions)
        ]), use_container_width=True, hide_index=True)
    st.caption(
        f"Threshold sweep: {len(sweep)} cutoffs from 0.00 to 1.00. "
        "Each cutoff converts P(PNEUMONIA) into a class assignment for the displayed metrics."
    )
    with st.expander("Detailed calibration and threshold explanation", expanded=True):
        for paragraph in explain_calibration(report)["paragraphs"]:
            st.write(paragraph)
    for class_name in sorted({item["predicted_class"] for item in predictions}):
        render_live_literature_context(class_name)


def _build_report_package(get_model_session) -> dict[str, bytes]:
    cases, predictions, calibration, sweep = _calibration_bundle(get_model_session)
    from reports import build_research_report, create_report_bundle
    records = [
        {
            "sample": case["case_id"],
            "ground_truth": case["label"],
            "model_output": result["model_output"],
            "highest_scoring_class": result["predicted_class"],
            "confidence": result["confidence"],
            "p_pneumonia": result["probability_pneumonia"],
            "image_sha256": case["sha256"],
        }
        for case, result in zip(cases, predictions)
    ]
    report = build_research_report(
        title="AURELIS — Public Chest X-ray Demonstration Report",
        experiment_type="public_validation_demo_inference_and_calibration",
        source=(
            f"{DATASET_ID}; 16-image validation split; {DATASET_CITATION}; "
            f"license {DATASET_LICENSE}. Model: deployed AURELIS ResNet-18 ONNX."
        ),
        summary={
            "images_processed": len(cases),
            "normal_labels": sum(case["label"] == "NORMAL" for case in cases),
            "pneumonia_labels": sum(case["label"] == "PNEUMONIA" for case in cases),
            "threshold_sweep_points": len(sweep),
        },
        metrics={
            "brier_score": calibration["brier_score"],
            "expected_calibration_error": calibration["ece"],
            "threshold_0_50": calibration["threshold_metrics"],
            "reliability_bins": calibration["reliability_bins"],
        },
        details={
            "dataset_url": DATASET_URL,
            "dataset_license": DATASET_LICENSE,
            "citation": DATASET_CITATION,
            "sample_note": "The report summarizes 16 labelled images from the public validation split.",
            "model_scope": "AURELIS ResNet-18 ONNX; classes NORMAL and PNEUMONIA.",
            "research_context": "AURELIS research prototype; values describe this model's outputs on the listed public validation samples.",
            "result_explanation": explain_calibration(calibration)["paragraphs"],
        },
        records=records,
    )
    return create_report_bundle(report)


def _render_reports_page(get_model_session) -> None:
    st.title("Research reports")
    st.caption("Downloadable reports built from actual model outputs on the public validation subset.")
    key = "aurelis_demo_report_package_v1"
    package = st.session_state.get(key)
    if package is None:
        with st.spinner("Generating PDF, CSV and JSON from the 16 real validation samples..."):
            package = _build_report_package(get_model_session)
        st.session_state[key] = package
    st.success("Report package generated from 16 actual public samples.")
    cols = st.columns(3)
    with cols[0]:
        st.download_button(
            "Download PDF report", data=package["pdf"],
            file_name="aurelis_public_demo_report.pdf", mime="application/pdf",
            use_container_width=True,
        )
    with cols[1]:
        st.download_button(
            "Download CSV data", data=package["csv"],
            file_name="aurelis_public_demo_report.csv", mime="text/csv",
            use_container_width=True,
        )
    with cols[2]:
        st.download_button(
            "Download JSON report", data=package["json"],
            file_name="aurelis_public_demo_report.json", mime="application/json",
            use_container_width=True,
        )
    st.caption(
        "Each export includes dataset attribution, licence, model details, sample count, "
        "probability metrics and the individual sample records."
    )
    report_data = json.loads(package["json"].decode("utf-8"))
    with st.expander("Detailed explanation included in the report", expanded=True):
        for paragraph in report_data.get("details", {}).get("result_explanation", []):
            st.write(paragraph)


def _render_vit_page(get_model_session) -> None:
    st.title("Offline ViT inference")
    st.caption("Verified Vision Transformer artifact availability and the real inference workflow.")
    cases = load_demo_cases()
    sample = cases[0]
    reference = _predictions_for_cases([sample], get_model_session)[0]
    st.image(_as_image(sample), caption=f"Public reference sample · {sample['case_id']}", use_container_width=True)
    st.caption(
        "ViT inference uses a paired ONNX model and export-metadata file. The reference panel "
        "below shows the deployed ResNet-18 output while the matching ViT package is prepared."
    )
    st.markdown("**Reference output · deployed ResNet-18 model**")
    st.metric("ResNet-18 output", reference["model_output"])
    st.metric("ResNet-18 top class score", f"{reference['confidence']:.1%}")
    reference_explanation = explain_probabilities(
        reference["probabilities"], reported_label=reference["model_output"]
    )
    st.subheader("Detailed reference-output explanation")
    for paragraph in reference_explanation["paragraphs"]:
        st.write(paragraph)
    render_live_literature_context(reference_explanation["top_class"])
    st.markdown(
        "A genuine ViT demo requires a fine-tuned ViT ONNX artifact, its paired export metadata, "
        "verified checkpoint provenance and recorded ONNX Runtime parity checks. The ResNet-18 "
        "reference above is not presented as a ViT prediction."
    )


def _render_foundation_page() -> None:
    st.title("Foundation research")
    st.caption("The real MAE/DINO pipeline and its reproducibility gates.")
    stages = [
        ("01", "Prepare pinned dataset", "Verify source revision, class order, image counts and split boundaries."),
        ("02", "Self-supervised pretraining", "Run the selected MAE or DINO-inspired encoder experiment."),
        ("03", "Representation probes", "Fit linear and k-NN probes and evaluate on internal validation."),
        ("04", "Fine-tuning", "Select checkpoints using internal validation and keep test data separate."),
        ("05", "ONNX export", "Verify provenance, dynamic-batch support and CPU inference parity."),
        ("06", "Package validation", "Require a reproducible, verified model package before publication."),
        ("07", "MAE/DINO comparison", "Compare compatible validated reports using validation metrics only."),
    ]
    for number, title, description in stages:
        st.markdown(
            '<div class="aurelis-demo-stage">'
            f'<span>{number}</span><div><b>{title}</b><p>{description}</p></div></div>',
            unsafe_allow_html=True,
        )
    st.caption(
        "The stages above map the MAE/DINO research workflow from dataset preparation through "
        "pretraining, representation probes, fine-tuning and ONNX packaging. The links below "
        "open the repository's reproducible training and comparison workflows."
    )
    with st.expander("How foundation-model results are calculated", expanded=True):
        st.write(
            "MAE and DINO-style training produce encoder representations. A linear probe and a "
            "k-NN probe are then evaluated on the same held-out internal validation split. "
            "Compatible reports are ranked by linear-probe validation balanced accuracy, with "
            "ROC-AUC and accuracy retained as secondary fields."
        )
        st.write(
            "For an actual comparison, every uploaded report must share its training-data "
            "fingerprint, random seed, class order, training-image count and validation-image "
            "count. The report's own measured values populate the comparison; no winner or "
            "score is created when those report files are absent."
        )
    render_live_literature_context("FOUNDATION")
    st.markdown(
        "[Open MAE/DINO training workflow](https://github.com/zubair13411/AURELIS/actions/workflows/foundation-vit-variants.yml)  \n"
        "[Open foundation comparison workflow](https://github.com/zubair13411/AURELIS/actions/workflows/compare-foundation-models.yml)"
    )


def _exit_demo() -> None:
    st.session_state["aurelis_mode"] = "workspace"
    st.session_state["aurelis_page"] = "home"


def _select_demo_page(page_key: str) -> None:
    st.session_state["aurelis_demo_page"] = page_key


def render_demo_workspace(get_model_session) -> None:
    """Render the isolated six-feature, read-only public demo."""
    st.markdown(
        """
        <style>
        .aurelis-demo-header{display:flex;align-items:center;justify-content:space-between;gap:1rem;border-bottom:1px solid rgba(93,79,55,.22);padding:.35rem 0 1rem;margin-bottom:1rem}
        .aurelis-demo-brand{font:700 1.8rem 'Cormorant Garamond',serif;letter-spacing:.08em;color:#29372f}
        .aurelis-demo-brand small{display:block;font:600 .62rem 'DM Sans',sans-serif;letter-spacing:.18em;color:#7a796b}
        .aurelis-demo-kicker{font:700 .68rem 'DM Sans',sans-serif;letter-spacing:.19em;color:#91483d;margin:.4rem 0 1.2rem}
        .aurelis-demo-title{font:600 clamp(3rem,6vw,5.3rem) 'Cormorant Garamond',serif;line-height:.95;color:#28342d;margin:0}
        .aurelis-demo-lead{font:400 1.05rem 'DM Sans',sans-serif;max-width:850px;color:#696c62;margin:1rem 0 2rem}
        .aurelis-demo-section{margin:1.8rem 0 1rem}
        .aurelis-demo-section small{font:700 .65rem 'DM Sans',sans-serif;letter-spacing:.18em;color:#827b65}
        .aurelis-demo-section h2{font:600 2.1rem 'Cormorant Garamond',serif;color:#2c382f;margin:.2rem 0}
        .aurelis-demo-card{height:100%;min-height:170px;padding:1.2rem;border:1px solid rgba(95,87,66,.21);background:linear-gradient(150deg,rgba(255,253,246,.96),rgba(239,234,220,.78));box-shadow:0 12px 34px rgba(65,57,42,.06);transition:transform .28s ease,box-shadow .28s ease}
        .aurelis-demo-card:hover{transform:translateY(-5px);box-shadow:0 18px 38px rgba(65,57,42,.12)}
        .aurelis-demo-card small{font:700 .68rem 'DM Sans',sans-serif;letter-spacing:.16em;color:#965e4b}
        .aurelis-demo-card h3{font:600 1.55rem 'Cormorant Garamond',serif;color:#303a31;margin:.55rem 0}
        .aurelis-demo-card p{font:.88rem/1.55 'DM Sans',sans-serif;color:#6b6b60}
        .aurelis-demo-method{margin:2rem 0;padding:1.4rem 1.6rem;border:1px solid rgba(86,99,79,.25);background:rgba(232,233,216,.54)}
        .aurelis-demo-method small{font:700 .64rem 'DM Sans',sans-serif;letter-spacing:.16em;color:#62715b}
        .aurelis-demo-method p{font:.98rem 'DM Sans',sans-serif;color:#343d34;line-height:1.8}
        .aurelis-demo-method span{font:.82rem 'DM Sans',sans-serif;color:#747267}
        .aurelis-demo-stage{display:flex;gap:1.1rem;align-items:flex-start;padding:.9rem 1rem;border-bottom:1px solid rgba(93,79,55,.16)}
        .aurelis-demo-stage>span{font:600 1.5rem 'Cormorant Garamond',serif;color:#945e4d;min-width:2rem}
        .aurelis-demo-stage b{font:600 1rem 'DM Sans',sans-serif;color:#303a31}
        .aurelis-demo-stage p{font:.86rem 'DM Sans',sans-serif;color:#777468;margin:.2rem 0}
        .st-key-aurelis_demo_exit button{background:#f7f1e8!important;color:#7e392f!important;border:1px solid #a95a4d!important;font-weight:700!important}
        .st-key-aurelis_demo_exit button:hover{background:#8b3e35!important;color:#fff!important;transform:translateY(-2px);box-shadow:0 8px 18px rgba(101,44,38,.18)}
        @media(prefers-reduced-motion:reduce){.aurelis-demo-card,.st-key-aurelis_demo_exit button{transition:none!important}}
        </style>
        """,
        unsafe_allow_html=True,
    )
    page_keys = [key for key, _ in DEMO_PAGES]
    st.session_state.setdefault("aurelis_demo_page", "overview")
    if st.session_state["aurelis_demo_page"] not in page_keys:
        st.session_state["aurelis_demo_page"] = "overview"

    brand_column, exit_column = st.columns([7, 1.4])
    with brand_column:
        st.markdown(
            '<div class="aurelis-demo-header"><div class="aurelis-demo-brand">AURELIS'
            '<small>INTERACTIVE RESEARCH PREVIEW</small></div>'
            '<span class="aurelis-demo-kicker">READ-ONLY / PUBLIC SAMPLE DATA</span></div>',
            unsafe_allow_html=True,
        )
    with exit_column:
        st.button(
            "Exit demo",
            key="aurelis_demo_exit",
            use_container_width=True,
            on_click=_exit_demo,
        )

    nav_columns = st.columns([1, 1.15, 1.08, .95, .8, 1.05, .9], gap="small")
    for column, (page_key, label) in zip(nav_columns, DEMO_PAGES):
        with column:
            st.button(
                label,
                key=f"aurelis_demo_nav_{page_key}",
                type="primary" if st.session_state["aurelis_demo_page"] == page_key else "secondary",
                use_container_width=True,
                on_click=_select_demo_page,
                args=(page_key,),
            )

    st.caption(_RESEARCH_PREVIEW_COPY)
    current = st.session_state["aurelis_demo_page"]
    st.markdown(
        '<div class="aurelis-demo-kicker">DEMO WORKSPACE / '
        + current.replace("_", " ").upper()
        + "</div>",
        unsafe_allow_html=True,
    )
    st.divider()
    try:
        if current == "overview":
            _render_overview(get_model_session)
        elif current == "image":
            _render_image_page(get_model_session)
        elif current == "explainability":
            _render_explainability_page(get_model_session)
        elif current == "calibration":
            _render_calibration_page(get_model_session)
        elif current == "reports":
            _render_reports_page(get_model_session)
        elif current == "vit":
            _render_vit_page(get_model_session)
        elif current == "foundation":
            _render_foundation_page()
    except Exception as error:
        st.error("The sample image or model output is temporarily unavailable.")
        st.caption(
            f"Technical detail: {type(error).__name__}. Reopen the page to retry the public-data workflow."
        )
        st.markdown(f"[Open the public dataset source]({DATASET_URL})")
    