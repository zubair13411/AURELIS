import base64
import csv
import io
import json
import tempfile
from pathlib import Path

import streamlit as st

from ui_enhancements import (
    render_breadcrumb,
    render_header,
    render_landing_overview,
    render_overview_cards,
    render_quick_tour,
    render_section_anchor,
    render_theme_toggle,
    render_top_navigation,
    render_ui_foundation,
    render_workflow_stepper,
)

st.set_page_config(
    page_title="AURELIS | Medical Imaging Workspace",
    page_icon="A",
    layout="wide",
    initial_sidebar_state="collapsed",
)

@st.cache_resource(show_spinner=False)
def get_model_session():
    """Load one shared ONNX inference session per running Streamlit process."""
    from inference import load_session

    return load_session()


def _open_demo() -> None:
    st.session_state["aurelis_mode"] = "demo"
    st.session_state["aurelis_demo_page"] = "overview"


def _clear_batch_results() -> None:
    st.session_state.pop("aurelis_batch_results", None)
    st.session_state.pop("aurelis_batch_signature", None)




# Home plus six independent feature routes; only the selected route renders controls.
_PAGE_KEYS = {"home", "upload", "explainability", "calibration", "reports", "vit", "research"}
st.session_state.setdefault("aurelis_page", "home")
if st.session_state.get("aurelis_page") not in _PAGE_KEYS:
    st.session_state["aurelis_page"] = "home"
active_page = st.session_state["aurelis_page"]

st.session_state.setdefault("aurelis_mode", "workspace")
st.session_state.setdefault("aurelis_theme", "dark")
render_ui_foundation()

# Demo is isolated and read-only: normal upload widgets are not rendered in this mode.
if st.session_state.get("aurelis_mode") == "demo":
    from demo_workspace import render_demo_workspace

    render_demo_workspace(get_model_session)
    st.stop()

st.markdown(
    """
    <style>
    .st-key-aurelis_demo_open button {
      background:linear-gradient(135deg,#a94c40,#7f302b)!important;
      color:#fff!important;
      border:1px solid #bd7566!important;
      border-radius:3px!important;
      box-shadow:0 7px 18px rgba(111,49,42,.15)!important;
      font-weight:700!important;
      letter-spacing:.13em!important;
      transition:transform .22s ease,box-shadow .22s ease,filter .22s ease!important;
    }
    .st-key-aurelis_demo_open button:hover {
      transform:translateY(-2px);
      box-shadow:0 12px 22px rgba(111,49,42,.22)!important;
      filter:brightness(1.08);
    }
    .st-key-aurelis_demo_open button:focus-visible {
      outline:3px solid #c88a75!important;
      outline-offset:3px!important;
    }
    @media(prefers-reduced-motion:reduce){.st-key-aurelis_demo_open button{transition:none!important}}
    </style>
    """,
    unsafe_allow_html=True,
)
brand_icon_path = Path(__file__).resolve().parent / "assets" / "aurelis-brand-mark.webp"
brand_icon_data = base64.b64encode(brand_icon_path.read_bytes()).decode("ascii")
brand_column, action_column = st.columns([8, 1.45])
with brand_column:
    st.markdown(
        '<div class="aurelis-workspace-brand">'
        '<span class="aurelis-brand-mark">'
        f'<img class="aurelis-brand-image" src="data:image/webp;base64,{brand_icon_data}" alt="AURELIS emblem">'
        '</span>'
        '<span><strong>AURELIS</strong><small>MEDICAL IMAGING RESEARCH WORKSPACE</small></span>'
        '</div>',
        unsafe_allow_html=True,
    )
with action_column:
    render_theme_toggle()
    st.button(
        "DEMO",
        key="aurelis_demo_open",
        use_container_width=True,
        on_click=_open_demo,
    )
render_top_navigation()

if active_page == "home":
    render_landing_overview()
else:
    page_labels = {
        "upload": "IMAGE ANALYSIS",
        "explainability": "MODEL EXPLAINABILITY",
        "calibration": "CALIBRATION LAB",
        "reports": "RESEARCH REPORTS",
        "vit": "OFFLINE VIT INFERENCE",
        "research": "FOUNDATION RESEARCH",
    }
    st.markdown(
        '<div class="aurelis-breadcrumb">AURELIS &nbsp; / &nbsp; WORKSPACES &nbsp; / &nbsp;'
        + page_labels[active_page]
        + '</div>',
        unsafe_allow_html=True,
    )

    # Reports read completed outputs from session state without showing the
    # original feature pages' widgets.
    results = st.session_state.get("aurelis_batch_results", [])
    explanation = st.session_state.get("aurelis_occlusion_result")
    calibration_report = st.session_state.get("aurelis_calibration_report")
    calibration_sweep = st.session_state.get("aurelis_calibration_sweep")

    if active_page == "research":
        import pandas as pd
        from result_explanations import explain_foundation_comparison
        from literature_context import render_live_literature_context

        render_section_anchor("aurelis-research")
        st.subheader("Foundation model research")
        st.caption("MAE/DINO experiment tracks and foundation-representation research.")
        with st.expander("MAE and DINO-inspired Vision Transformer research tracks", expanded=True):
            st.markdown(
                "- **MAE-style ViT:** masked image-patch reconstruction for self-supervised representation learning.\n"
                "- **DINO-inspired ViT:** student/EMA-teacher cross-view self-distillation.\n"
                "- **Embedding evaluation:** training-only logistic linear probe and distance-weighted k-NN probe, plus effective-rank and class-geometry diagnostics.\n"
                "- **Transfer learning:** supervised ViT fine-tuning with training-subset class weights, internal validation checkpoint selection, and a separate test evaluation.\n"
                "- **Deployment artifact checks:** dynamic-batch ONNX export and CPU Runtime parity tests.\n"
                "- **Offline inference:** SHA-256/provenance-checked predictions from a saved ViT research checkpoint.\n"
                "- **Representation comparison:** rank encoders using internal validation only; public test metrics are excluded from selection.\n"
            )
            st.caption(
                "These are separate research pipelines. Their training does not run on the public Render inference service, "
                "and their checkpoints do not automatically replace the published ResNet-18 serving model."
            )
            st.markdown(
                "[Open the reproducible MAE/DINO training workflow](https://github.com/zubair13411/AURELIS/actions/workflows/foundation-vit-variants.yml)"
                "[Open the MAE/DINO comparison workflow](https://github.com/zubair13411/AURELIS/actions/workflows/compare-foundation-models.yml)"
            )
        
        st.divider()
        with st.expander("Foundation Representation Comparison", expanded=True):
            st.caption(
                "Compare two or more frozen-encoder probe reports. Reports must share the exact "
                "training-dataset SHA-256 fingerprint, seed, class order, training-image count, "
                "and validation split size. Ranking uses internal validation balanced accuracy only; "
                "public test-split metrics are never used to select a winner."
            )
            foundation_report_files = st.file_uploader(
                "Upload two or more foundation linear-probe JSON reports",
                type=["json"],
                accept_multiple_files=True,
                key="aurelis_foundation_compare_reports",
            )
            report_signature = tuple(item.name for item in foundation_report_files)
            if st.button(
                "Compare Foundation Representations",
                key="aurelis_compare_foundation",
                help="Compare the selected existing probe reports using the current validation-only comparison logic.",
            ):
                if len(foundation_report_files) < 2:
                    st.error("Upload at least two different foundation probe reports.")
                elif any(len(item.getvalue()) > 5 * 1024 * 1024 for item in foundation_report_files):
                    st.error("Each probe report must be 5 MB or smaller.")
                else:
                    try:
                        with tempfile.TemporaryDirectory(prefix="aurelis-foundation-compare-") as temporary_directory:
                            work_dir = Path(temporary_directory)
                            report_paths = []
                            for index, item in enumerate(foundation_report_files, start=1):
                                report_path = work_dir / f"probe-report-{index}.json"
                                report_path.write_bytes(item.getvalue())
                                report_paths.append(report_path)
                            from compare_foundation_reports import compare_foundation_reports
        
                            comparison = compare_foundation_reports(report_paths)
                        st.session_state["aurelis_foundation_comparison"] = comparison
                        st.session_state["aurelis_foundation_comparison_signature"] = report_signature
                    except Exception as error:
                        st.session_state.pop("aurelis_foundation_comparison", None)
                        st.session_state.pop("aurelis_foundation_comparison_signature", None)
                        st.error("Foundation reports could not be compared.")
                        st.error(f"{type(error).__name__}: {error}")
        
            if (
                st.session_state.get("aurelis_foundation_comparison")
                and st.session_state.get("aurelis_foundation_comparison_signature") == report_signature
            ):
                comparison = st.session_state["aurelis_foundation_comparison"]
                display_rows = [
                    {
                        "Rank": row["validation_rank"],
                        "Foundation method": row["foundation_method"],
                        "Validation balanced accuracy": row["linear_validation_balanced_accuracy"],
                        "Validation ROC-AUC": row["linear_validation_roc_auc"],
                        "k-NN validation balanced accuracy": row["knn_validation_balanced_accuracy"],
                        "Training embedding effective rank": row["training_embedding_effective_rank"],
                    }
                    for row in comparison["results"]
                ]
                st.dataframe(pd.DataFrame(display_rows), use_container_width=True, hide_index=True)
                st.caption(
                    "Ranking metric: internal validation balanced accuracy. "
                    "Test-split metrics used for selection: No."
                )
                st.download_button(
                    "Download validation-only comparison (JSON)",
                    data=json.dumps(comparison, indent=2, ensure_ascii=False),
                    file_name="aurelis_foundation_validation_comparison.json",
                    mime="application/json",
                )
                st.caption(
                    "The table ranks the uploaded encoder reports by internal validation balanced accuracy "
                    "and displays their validation scores and embedding diagnostics."
                )
                st.subheader("Why the reports received these ranks")
                for paragraph in explain_foundation_comparison(comparison)["paragraphs"]:
                    st.write(paragraph)
                render_live_literature_context("FOUNDATION")
    elif active_page == "vit":
        import pandas as pd
        from result_explanations import explain_probabilities
        from literature_context import render_live_literature_context
        from upload_state import safe_upload_suffix

        render_section_anchor("aurelis-vit")
        st.subheader("Offline ViT ONNX Research Inference")
        st.caption("Run a verified, research-only Vision Transformer ONNX model using its matching export metadata.")
        with st.expander("Model inputs and inference", expanded=True):
            st.caption(
                "Use a fine-tuned ViT ONNX model and its matching export metadata from a validated "
                "experiment package. The model hash, foundation provenance, research-only flags, "
                "and recorded batch-1/batch-3 parity are checked before inference."
            )
            vit_image_file = st.file_uploader(
                "Upload image for ViT ONNX research inference",
                type=["jpg", "jpeg", "png", "bmp"],
                key="aurelis_vit_onnx_image",
            )
            vit_onnx_file = st.file_uploader(
                "Upload fine-tuned ViT ONNX model",
                type=["onnx"],
                key="aurelis_vit_onnx_model",
            )
            vit_metadata_file = st.file_uploader(
                "Upload matching ViT ONNX export metadata JSON",
                type=["json"],
                key="aurelis_vit_onnx_metadata",
            )
            vit_upload_signature = tuple(
                item.name if item is not None else None
                for item in (vit_image_file, vit_onnx_file, vit_metadata_file)
            )
            if st.button(
                "Run Offline ViT Research Inference",
                key="aurelis_run_vit_onnx",
                help="Use the uploaded model and its matching metadata with the existing offline inference workflow.",
            ):
                if not all((vit_image_file, vit_onnx_file, vit_metadata_file)):
                    st.error("Upload the image, ONNX model, and matching metadata JSON first.")
                elif len(vit_image_file.getvalue()) > 10 * 1024 * 1024:
                    st.error("The image upload must be 10 MB or smaller.")
                elif len(vit_onnx_file.getvalue()) > 120 * 1024 * 1024:
                    st.error("The ONNX model upload must be 120 MB or smaller.")
                elif len(vit_metadata_file.getvalue()) > 2 * 1024 * 1024:
                    st.error("The metadata JSON upload must be 2 MB or smaller.")
                else:
                    try:
                        with st.spinner("Verifying model provenance and running ONNX Runtime inference..."):
                            with tempfile.TemporaryDirectory(prefix="aurelis-vit-onnx-") as temporary_directory:
                                work_dir = Path(temporary_directory)
                                image_suffix = safe_upload_suffix(
                                    vit_image_file.name, {".jpg", ".jpeg", ".png", ".bmp"}
                                )
                                image_path = work_dir / f"input-image{image_suffix}"
                                model_path = work_dir / "uploaded-model.onnx"
                                metadata_path = work_dir / "uploaded-model-metadata.json"
                                image_path.write_bytes(vit_image_file.getvalue())
                                model_path.write_bytes(vit_onnx_file.getvalue())
                                metadata_path.write_bytes(vit_metadata_file.getvalue())
                                from predict_vit_onnx import predict_vit_onnx
        
                                prediction = predict_vit_onnx(
                                    image_path, model_path, metadata_path
                                )
                        st.session_state["aurelis_vit_onnx_result"] = prediction
                        st.session_state["aurelis_vit_onnx_signature"] = vit_upload_signature
                    except Exception as error:
                        st.session_state.pop("aurelis_vit_onnx_result", None)
                        st.session_state.pop("aurelis_vit_onnx_signature", None)
                        st.error("ViT ONNX research inference could not be completed.")
                        st.error(f"{type(error).__name__}: {error}")
        
            if (
                st.session_state.get("aurelis_vit_onnx_result")
                and st.session_state.get("aurelis_vit_onnx_signature") == vit_upload_signature
            ):
                vit_result = st.session_state["aurelis_vit_onnx_result"]
                st.markdown("**Model output · AURELIS research prototype**")
                result_columns = st.columns(2)
                result_columns[0].metric("Model output class", vit_result["predicted_class"])
                result_columns[1].metric("Top class score", f"{vit_result['confidence']:.2%}")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"Class": label, "Model probability": probability}
                            for label, probability in vit_result["class_probabilities"].items()
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                st.subheader("Detailed model-result explanation")
                vit_explanation = explain_probabilities(
                    vit_result["class_probabilities"],
                    reported_label=vit_result["predicted_class"],
                    model_name=vit_result.get("model", "uploaded Vision Transformer ONNX"),
                    image_size=int(vit_result.get("image_size", 224)),
                )
                for paragraph in vit_explanation["paragraphs"]:
                    st.write(paragraph)
                st.caption("Verified ONNX SHA-256: " + vit_result["onnx_sha256"])
                render_live_literature_context(vit_explanation["top_class"])
        
        st.divider()
    elif active_page == "upload":
        import pandas as pd
        from batch_inference import results_to_csv, run_batch_inference
        from result_explanations import explain_batch_results, explain_probabilities
        from literature_context import render_live_literature_context
        from upload_state import uploaded_files_signature

        render_section_anchor("aurelis-upload")
        st.subheader("Image analysis workspace")
        st.caption("Prepare an image batch, review the experimental output, and export your research records.")
        render_workflow_stepper()
        uploaded_files = st.file_uploader(
            "Upload Chest X-ray images or ZIP archives", type=["jpg", "jpeg", "png", "zip"],
            accept_multiple_files=True,
            help="Up to 100 uploads per batch. ZIP members are processed in memory and are never extracted to disk.",
        )
        batch_signature = uploaded_files_signature(uploaded_files or [])
        if uploaded_files:
            st.caption(f"{len(uploaded_files)} upload(s) selected. Maximum: 100 uploads.")
            with st.expander(f"Upload queue · {len(uploaded_files)} item(s)", expanded=True):
                queue_rows = [
                    {
                        "Order": index,
                        "File": item.name,
                        "Format": Path(item.name).suffix.lower().lstrip(".").upper() or "FILE",
                        "Size": f"{item.size / 1024:.1f} KB",
                    }
                    for index, item in enumerate(uploaded_files, start=1)
                ]
                st.dataframe(pd.DataFrame(queue_rows), use_container_width=True, hide_index=True)
            if st.button(
                "Run Experimental Batch Analysis",
                type="primary",
                help="Run the existing batch workflow on the images and ZIP files currently in the upload queue.",
            ):
                try:
                    with st.spinner("Loading model and processing the batch..."):
                        session = get_model_session()
                        results = run_batch_inference(uploaded_files, session)
                    st.session_state["aurelis_batch_results"] = results
                    st.session_state["aurelis_batch_signature"] = batch_signature
                    st.toast("Batch analysis complete", icon="✅")
                except Exception as error:
                    st.error("Unable to process the batch.")
                    st.error(f"{type(error).__name__}: {error}")
        
        results = st.session_state.get("aurelis_batch_results", [])
        if st.session_state.get("aurelis_batch_signature") != batch_signature:
            results = []
        if results:
            successful = sum(item["status"] == "SUCCESS" for item in results)
            failed = len(results) - successful
            st.subheader("Experimental Batch Results")
            summary_tab, detail_tab = st.tabs(["Summary", "Detailed results"])
            with summary_tab:
                col1, col2, col3 = st.columns(3)
                col1.metric("Processed", len(results))
                col2.metric("Successful", successful)
                col3.metric("Failed", failed)
                st.caption("Batch processing summary from the current session.")
                batch_explanation = explain_batch_results(results)
                st.subheader("What happened in this batch")
                for paragraph in batch_explanation["paragraphs"]:
                    st.write(paragraph)
            with detail_tab:
                st.dataframe([
                    {
                        "Source": item["source_file"], "Image": item["image_file"], "Status": item["status"],
                        "Experimental output": item["prediction"],
                        "Top class score": f"{item['confidence'] * 100:.2f}%" if item["confidence"] is not None else "",
                        "NORMAL score": item.get("probabilities", {}).get("NORMAL", ""),
                        "PNEUMONIA score": item.get("probabilities", {}).get("PNEUMONIA", ""),
                        "Error": item["error"],
                    } for item in results
                ], use_container_width=True, hide_index=True)
                for item in results:
                    if item.get("status") != "SUCCESS":
                        continue
                    with st.expander(f"Detailed interpretation · {item['image_file']}"):
                        probabilities = item.get("probabilities") or {}
                        if probabilities:
                            item_explanation = explain_probabilities(
                                probabilities, reported_label=item.get("prediction")
                            )
                            for paragraph in item_explanation["paragraphs"]:
                                st.write(paragraph)
                        else:
                            st.write(item.get("message") or "No class-wise probability vector was returned for this row.")
                classes_to_search = sorted({
                    explain_probabilities(item["probabilities"], reported_label=item.get("prediction"))["top_class"]
                    for item in results
                    if item.get("status") == "SUCCESS" and item.get("probabilities")
                })
                for class_name in classes_to_search:
                    render_live_literature_context(class_name)
                st.download_button("Download batch results (CSV)", data=results_to_csv(results),
                    file_name="aurelis_batch_results.csv", mime="text/csv")
            st.button(
                "Clear batch results",
                key="aurelis_clear_batch_results",
                on_click=_clear_batch_results,
            )
        
        st.divider()
    elif active_page == "explainability":
        from PIL import Image, UnidentifiedImageError
        from explainability import compute_occlusion_explanation
        from result_explanations import explain_occlusion
        from literature_context import render_live_literature_context
        from upload_state import uploaded_files_signature

        render_section_anchor("aurelis-explainability")
        st.subheader("Experimental Explainable AI")
        st.caption(
            "Occlusion sensitivity replaces image patches with the image-channel mean and measures "
            "how each replacement changes the selected class score. The heatmap highlights the "
            "regions with the strongest effect on that score."
        )
        explain_file = st.file_uploader("Upload one image for an occlusion sensitivity map",
            type=["jpg", "jpeg", "png"], accept_multiple_files=False, key="aurelis_explain_image")
        with st.expander("Advanced explanation settings", expanded=False):
            patch_size = st.select_slider("Occlusion patch size (pixels)", options=[16, 24, 32, 48, 64], value=32)
            stride_options = [value for value in [16, 24, 32] if value <= patch_size]
            stride = st.select_slider("Occlusion stride (pixels)", options=stride_options, value=min(16, max(stride_options)))
            target_choice = st.selectbox("Class to explain", options=["Predicted class", "NORMAL", "PNEUMONIA"])
        explain_signature = (
            uploaded_files_signature([explain_file]) + (patch_size, stride, target_choice)
            if explain_file is not None else None
        )
        if explain_file and st.button(
            "Generate Occlusion Sensitivity Map",
            help="Generate the existing occlusion sensitivity visual for the selected image.",
        ):
            try:
                explain_file.seek(0)
                with Image.open(explain_file) as uploaded_image:
                    uploaded_image.verify()
                explain_file.seek(0)
                with Image.open(explain_file) as uploaded_image:
                    uploaded_image.load()
                    research_image = uploaded_image.convert("RGB")
                with st.spinner("Evaluating occluded image patches..."):
                    explanation = compute_occlusion_explanation(
                        get_model_session(), research_image,
                        target_class=None if target_choice == "Predicted class" else target_choice,
                        patch_size=patch_size, stride=stride)
                st.session_state["aurelis_occlusion_result"] = explanation
                st.session_state["aurelis_occlusion_source"] = research_image
                st.session_state["aurelis_occlusion_signature"] = explain_signature
                st.toast("Visual explanation generated", icon="✅")
            except (OSError, UnidentifiedImageError, ValueError, RuntimeError) as error:
                st.error("Unable to generate the occlusion map.")
                st.error(f"{type(error).__name__}: {error}")
            except Exception as error:
                st.error("Unexpected error while generating the occlusion map.")
                st.error(f"{type(error).__name__}: {error}")
        
        explanation = st.session_state.get("aurelis_occlusion_result")
        if st.session_state.get("aurelis_occlusion_signature") != explain_signature:
            explanation = None
        if explanation:
            summary_tab, image_tab, interpretation_tab = st.tabs(["Summary", "Image viewer", "Interpretation"])
            with summary_tab:
                st.markdown("**Experimental model output**")
                metric1, metric2, metric3 = st.columns(3)
                metric1.metric("Predicted class", explanation["prediction"])
                metric2.metric("Top class score", f"{explanation['confidence'] * 100:.2f}%")
                metric3.metric("Patches evaluated", explanation["patches_evaluated"])
            with image_tab:
                source_image = st.session_state.get("aurelis_occlusion_source")
                if source_image is not None:
                    st.image(source_image, caption="Original input image (resized for the model).", use_container_width=True)
                st.image(explanation["heatmap_image"], caption="Signed occlusion sensitivity map (red: score decreased when hidden; blue: score increased when hidden).", use_container_width=True)
                st.image(explanation["overlay_image"], caption="Occlusion sensitivity overlay on the resized input image.", use_container_width=True)
                st.caption("Select an image to open the zoom and pan viewer.")
            with interpretation_tab:
                st.subheader("What the heatmap measured")
                for paragraph in explain_occlusion(explanation)["paragraphs"]:
                    st.write(paragraph)
                render_live_literature_context(explanation["target_class"])
        
        st.divider()
    elif active_page == "calibration":
        import pandas as pd
        from calibration import (
            calculate_calibration,
            parse_probability_csv,
            threshold_results_to_csv,
            threshold_sweep,
        )
        from result_explanations import explain_calibration
        from literature_context import render_live_literature_context

        render_section_anchor("aurelis-calibration")
        st.subheader("Experimental Model Calibration & Threshold Explorer")
        st.caption("Upload labelled predictions containing the true label and the model's P(PNEUMONIA) score. This tool calculates research calibration and threshold metrics from those supplied rows only.")
        calibration_signature = None
        calibration_file = st.file_uploader("Upload labelled prediction CSV", type=["csv"],
            accept_multiple_files=False, key="aurelis_calibration_csv",
            help="Required columns: a binary label (0/1 or NORMAL/PNEUMONIA) and the P(PNEUMONIA) score (0–1).")
        if calibration_file is not None:
            try:
                calibration_text = calibration_file.getvalue().decode("utf-8-sig")
                calibration_headers = next(csv.reader(io.StringIO(calibration_text)), [])
                if len(calibration_headers) < 2:
                    st.error("CSV must contain a header and at least two columns.")
                else:
                    preferred_label = "label" if "label" in calibration_headers else calibration_headers[0]
                    preferred_probability = next((name for name in ["probability_pneumonia", "pneumonia_probability", "p_pneumonia"] if name in calibration_headers), calibration_headers[1])
                    label_column = st.selectbox("True-label column", calibration_headers,
                        index=calibration_headers.index(preferred_label), key="aurelis_cal_label_col")
                    probability_column = st.selectbox("P(PNEUMONIA) score column", calibration_headers,
                        index=calibration_headers.index(preferred_probability), key="aurelis_cal_prob_col")
                    threshold = st.slider("Classification threshold", min_value=0.0, max_value=1.0,
                        value=0.5, step=0.01, key="aurelis_cal_threshold")
                    bins = st.select_slider("Reliability diagram bins", options=[5, 10, 15, 20],
                        value=10, key="aurelis_cal_bins")
                    calibration_payload = calibration_file.getvalue()
                    calibration_signature = (calibration_file.name, hashlib.sha256(calibration_payload).hexdigest(),
                        label_column, probability_column, threshold, bins)
                    if st.button(
                        "Calculate Calibration & Threshold Metrics",
                        help="Calculate the existing calibration and threshold statistics from the uploaded labelled CSV.",
                    ):
                        labels, probabilities = parse_probability_csv(calibration_payload,
                            label_column=label_column, probability_column=probability_column)
                        report = calculate_calibration(labels, probabilities, n_bins=bins, threshold=threshold)
                        sweep = threshold_sweep(labels, probabilities)
                        st.session_state["aurelis_calibration_report"] = report
                        st.session_state["aurelis_calibration_sweep"] = sweep
                        st.session_state["aurelis_calibration_signature"] = calibration_signature
                        st.toast("Calibration analysis ready", icon="✅")
            except (UnicodeDecodeError, ValueError, csv.Error) as error:
                st.error(f"Unable to read calibration data: {error}")
        
        calibration_report = st.session_state.get("aurelis_calibration_report")
        calibration_sweep = st.session_state.get("aurelis_calibration_sweep")
        if calibration_signature != st.session_state.get("aurelis_calibration_signature"):
            calibration_report = None
            calibration_sweep = None
        if calibration_report and calibration_sweep:
            calibration_tab, threshold_tab = st.tabs(["Calibration summary", "Threshold analysis"])
            with calibration_tab:
                st.markdown("**Calibration summary from uploaded labelled rows**")
                cal1, cal2, cal3 = st.columns(3)
                cal1.metric("Observations", calibration_report["n"])
                cal2.metric("Brier score", f"{calibration_report['brier_score']:.4f}")
                cal3.metric("ECE", f"{calibration_report['ece']:.4f}")
                nonempty_bins = [row for row in calibration_report["reliability_bins"] if row["count"] > 0]
                st.markdown("**Reliability diagram data**")
                if nonempty_bins:
                    reliability_frame = pd.DataFrame([{
                        "Mean predicted probability": row["mean_probability"],
                        "Observed positive frequency": row["observed_frequency"],
                        "Observations": row["count"],
                    } for row in nonempty_bins])
                    st.scatter_chart(reliability_frame, x="Mean predicted probability",
                        y="Observed positive frequency", size="Observations")
                    st.dataframe(reliability_frame, use_container_width=True, hide_index=True)
                else:
                    st.info("No observations were available for the selected reliability bins.")
                st.caption(calibration_report["interpretation"])
            with threshold_tab:
                current_metrics = calibration_report["threshold_metrics"]
                st.markdown("**Selected-threshold performance**")
                metric_cols = st.columns(4)
                metric_cols[0].metric("Accuracy", f"{current_metrics['accuracy']:.3f}")
                metric_cols[1].metric("Precision", f"{current_metrics['precision']:.3f}")
                metric_cols[2].metric("Recall", f"{current_metrics['recall']:.3f}")
                metric_cols[3].metric("Specificity", f"{current_metrics['specificity']:.3f}")
                st.write({"TP": current_metrics["tp"], "FP": current_metrics["fp"], "TN": current_metrics["tn"],
                    "FN": current_metrics["fn"], "F1": current_metrics["f1"],
                    "Balanced accuracy": current_metrics["balanced_accuracy"]})
                st.markdown("**Threshold sweep (0.00–1.00)**")
                sweep_frame = pd.DataFrame(calibration_sweep)
                st.line_chart(sweep_frame.set_index("threshold")[["accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy"]])
                st.dataframe(sweep_frame[["threshold", "tp", "fp", "tn", "fn", "accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy"]], use_container_width=True, hide_index=True)
                st.download_button("Download threshold sweep (CSV)", data=threshold_results_to_csv(calibration_sweep),
                    file_name="aurelis_threshold_sweep.csv", mime="text/csv")
            with st.expander("Detailed calibration and threshold explanation", expanded=True):
                for paragraph in explain_calibration(calibration_report)["paragraphs"]:
                    st.write(paragraph)
            for class_name in ("NORMAL", "PNEUMONIA"):
                render_live_literature_context(class_name)
        
        
        st.divider()
    elif active_page == "reports":
        from reports import build_research_report, create_report_bundle
        from result_explanations import (
            explain_batch_results,
            explain_calibration,
            explain_occlusion,
            explain_report_contents,
        )

        render_section_anchor("aurelis-reports")
        st.subheader("Automated Research Report Generator")
        st.caption(
            "Create PDF, CSV, and JSON exports from an existing benchmark artifact or results generated in this session. "
            "No new performance values are estimated or fabricated."
        )
        report_options = ["Stored independent benchmark"]
        if results:
            report_options.append("Latest batch inference")
        if calibration_report and calibration_sweep:
            report_options.append("Latest calibration analysis")
        if explanation:
            report_options.append("Latest occlusion explanation")
        report_choice = st.selectbox("Experiment to report", report_options, key="aurelis_report_source")
        if st.button(
            "Generate PDF + CSV + JSON report package",
            help="Export a report from the selected existing experiment data.",
        ):
            try:
                if report_choice == "Stored independent benchmark":
                    metrics_path = Path(__file__).with_name("final_metrics.json")
                    with metrics_path.open("r", encoding="utf-8") as handle:
                        benchmark = json.load(handle)
                    report = build_research_report(
                        title="AURELIS — Stored Independent Benchmark",
                        experiment_type="independent_model_benchmark",
                        source="Repository artifact: final_metrics.json (pre-existing benchmark; not recomputed during report generation)",
                        summary={
                            "model": benchmark.get("model"),
                            "test_images": benchmark.get("test_images"),
                            "class_mapping": benchmark.get("class_mapping"),
                        },
                        metrics={
                            key: value for key, value in benchmark.items()
                            if key not in {"project", "model", "test_images", "class_mapping"}
                        },
                        details={
                            "provenance": "Values copied from the repository's existing final_metrics.json artifact.",
                            "source_note": "This report reproduces values stored in the repository's independent benchmark artifact.",
                            "result_explanation": [
                                f"The stored benchmark records {benchmark.get('test_images')} test image(s) for the {benchmark.get('model', 'recorded model')}.",
                                "The metrics in this report are read from final_metrics.json and are not recalculated from the uploaded images in the current session.",
                                "Accuracy counts all correct predictions; sensitivity/recall measures the positive class; specificity measures the negative class. The confusion-matrix counts in the report show the underlying error types.",
                            ],
                        },
                        records=[
                            {
                                "class": "NORMAL",
                                "true_negatives": benchmark.get("true_negatives"),
                                "false_positives": benchmark.get("false_positives"),
                            },
                            {
                                "class": "PNEUMONIA",
                                "false_negatives": benchmark.get("false_negatives"),
                                "true_positives": benchmark.get("true_positives"),
                            },
                        ],
                    )
                elif report_choice == "Latest batch inference":
                    batch_rows = st.session_state["aurelis_batch_results"]
                    successful = [row for row in batch_rows if row.get("status") == "SUCCESS"]
                    counts = {}
                    for row in successful:
                        label = row.get("prediction", "UNKNOWN")
                        counts[label] = counts.get(label, 0) + 1
                    total = len(batch_rows)
                    report = build_research_report(
                        title="AURELIS — Batch Inference Summary",
                        experiment_type="batch_inference",
                        source="Latest in-memory batch inference session results",
                        summary={
                            "processed_items": total,
                            "successful_predictions": len(successful),
                            "failed_items": total - len(successful),
                            "prediction_label_counts": counts,
                        },
                        metrics={"processing_success_rate": len(successful) / total if total else 0.0},
                        details={
                            "interpretation": (
                                "These are processing and output counts only. No ground-truth labels were supplied, "
                                "so accuracy, sensitivity, or specificity are not calculated."
                            ),
                            "result_explanation": explain_batch_results(batch_rows)["paragraphs"],
                        },
                        records=[
                            {
                                "item_number": index,
                                "status": row.get("status"),
                                "prediction": row.get("prediction"),
                                "confidence": row.get("confidence"),
                                "class_probabilities": row.get("probabilities", {}),
                                "error": row.get("error"),
                            }
                            for index, row in enumerate(batch_rows, start=1)
                        ],
                    )
                elif report_choice == "Latest calibration analysis":
                    cal = st.session_state["aurelis_calibration_report"]
                    sweep = st.session_state["aurelis_calibration_sweep"]
                    report = build_research_report(
                        title="AURELIS — Calibration and Threshold Analysis",
                        experiment_type="calibration_and_threshold_analysis",
                        source="Latest uploaded labelled prediction CSV in this session",
                        summary={
                            "observations": cal["n"],
                            "positive_count": cal["positive_count"],
                            "negative_count": cal["negative_count"],
                            "selected_threshold": cal["threshold"],
                        },
                        metrics={
                            "brier_score": cal["brier_score"],
                            "ece": cal["ece"],
                            "selected_threshold_metrics": cal["threshold_metrics"],
                        },
                        details={
                            "score_semantics": cal["score_semantics"],
                            "reliability_bins": cal["reliability_bins"],
                            "interpretation": cal["interpretation"],
                            "result_explanation": explain_calibration(cal)["paragraphs"],
                        },
                        records=sweep,
                    )
                else:
                    xai = st.session_state["aurelis_occlusion_result"]
                    report = build_research_report(
                        title="AURELIS — Occlusion Sensitivity Explanation",
                        experiment_type="occlusion_sensitivity",
                        source="Latest single-image occlusion analysis in this session",
                        summary={
                            "predicted_class": xai["prediction"],
                            "model_score": xai["confidence"],
                            "target_class": xai["target_class"],
                            "target_probability": xai["target_probability"],
                        },
                        metrics={
                            "patches_evaluated": xai["patches_evaluated"],
                            "patch_size": xai["patch_size"],
                            "stride": xai["stride"],
                        },
                        details={
                            "class_probabilities": xai["class_probabilities"],
                            "interpretation": xai["explanation_note"],
                            "result_explanation": explain_occlusion(xai)["paragraphs"],
                        },
                    )
                bundle = create_report_bundle(report)
                st.session_state["aurelis_report_bundle"] = bundle
                st.session_state["aurelis_report_choice"] = report_choice
                st.toast("Research report package generated", icon="✅")
            except Exception as error:
                st.error("Unable to generate the research report.")
                st.error(f"{type(error).__name__}: {error}")
        
        report_bundle = st.session_state.get("aurelis_report_bundle")
        if report_bundle and st.session_state.get("aurelis_report_choice") == report_choice:
            st.success("Research report package generated from the selected experiment data.")
            st.download_button(
                "Download research report (PDF)", data=report_bundle["pdf"],
                file_name="aurelis_research_report.pdf", mime="application/pdf",
            )
            st.download_button(
                "Download research report (CSV)", data=report_bundle["csv"],
                file_name="aurelis_research_report.csv", mime="text/csv",
            )
            st.download_button(
                "Download research report (JSON)", data=report_bundle["json"],
                file_name="aurelis_research_report.json", mime="application/json",
            )
            generated_report = json.loads(report_bundle["json"].decode("utf-8"))
            narrative = generated_report.get("details", {}).get("result_explanation", [])
            with st.expander("Detailed explanation of this report", expanded=True):
                for paragraph in explain_report_contents(generated_report):
                    st.write(paragraph)
                for paragraph in narrative:
                    st.write(paragraph)
