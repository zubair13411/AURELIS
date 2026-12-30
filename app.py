import csv
import hashlib
import io
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from batch_inference import results_to_csv, run_batch_inference
from calibration import calculate_calibration, parse_probability_csv, threshold_results_to_csv, threshold_sweep
from explainability import compute_occlusion_explanation
from inference import load_session

st.set_page_config(page_title="AURELIS | Research Prototype", page_icon="🩺", layout="centered")

@st.cache_resource(show_spinner=False)
def get_model_session():
    """Load one shared ONNX inference session per running Streamlit process."""
    return load_session()

st.title("AURELIS")
st.subheader("Experimental Chest X-ray Classification")
st.warning(
    "RESEARCH PROTOTYPE ONLY: This tool is not clinically validated. "
    "It must not be used for diagnosis, treatment, or medical triage. "
    "Model outputs and visual explanations are not medical advice."
)
st.markdown("Upload one or more chest X-ray images, or a ZIP archive containing images, to explore experimental machine-learning outputs.")

uploaded_files = st.file_uploader(
    "Upload Chest X-ray images or ZIP archives", type=["jpg", "jpeg", "png", "zip"],
    accept_multiple_files=True,
    help="Up to 100 uploads per batch. ZIP members are processed in memory and are never extracted to disk.",
)
if uploaded_files:
    st.caption(f"{len(uploaded_files)} upload(s) selected. Maximum: 100 uploads.")
    if st.button("Run Experimental Batch Analysis", type="primary"):
        try:
            with st.spinner("Loading model and processing the batch..."):
                session = get_model_session()
                results = run_batch_inference(uploaded_files, session)
            st.session_state["aurelis_batch_results"] = results
        except Exception as error:
            st.error("Unable to process the batch.")
            st.error(f"{type(error).__name__}: {error}")

results = st.session_state.get("aurelis_batch_results", [])
if results:
    successful = sum(item["status"] == "SUCCESS" for item in results)
    failed = len(results) - successful
    st.subheader("Experimental Batch Results")
    col1, col2, col3 = st.columns(3)
    col1.metric("Processed", len(results))
    col2.metric("Successful", successful)
    col3.metric("Failed", failed)
    st.dataframe([
        {
            "Source": item["source_file"], "Image": item["image_file"], "Status": item["status"],
            "Experimental output": item["prediction"],
            "Model score": f"{item['confidence'] * 100:.2f}%" if item["confidence"] is not None else "",
            "Error": item["error"],
        } for item in results
    ], use_container_width=True, hide_index=True)
    st.download_button("Download batch results (CSV)", data=results_to_csv(results),
        file_name="aurelis_batch_results.csv", mime="text/csv")
    if st.button("Clear batch results"):
        st.session_state.pop("aurelis_batch_results", None)
        st.rerun()

st.divider()
st.subheader("Experimental Explainable AI")
st.caption("Occlusion sensitivity: image patches are replaced with the image-channel mean, and changes in the selected model score are visualized. This is not a clinical finding.")
explain_file = st.file_uploader("Upload one image for an occlusion sensitivity map",
    type=["jpg", "jpeg", "png"], accept_multiple_files=False, key="aurelis_explain_image")
patch_size = st.select_slider("Occlusion patch size (pixels)", options=[16, 24, 32, 48, 64], value=32)
stride_options = [value for value in [16, 24, 32] if value <= patch_size]
stride = st.select_slider("Occlusion stride (pixels)", options=stride_options, value=min(16, max(stride_options)))
target_choice = st.selectbox("Class to explain", options=["Predicted class", "NORMAL", "PNEUMONIA"])
if explain_file and st.button("Generate Occlusion Sensitivity Map"):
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
    except (OSError, UnidentifiedImageError, ValueError, RuntimeError) as error:
        st.error("Unable to generate the occlusion map.")
        st.error(f"{type(error).__name__}: {error}")
    except Exception as error:
        st.error("Unexpected error while generating the occlusion map.")
        st.error(f"{type(error).__name__}: {error}")

explanation = st.session_state.get("aurelis_occlusion_result")
if explanation:
    st.markdown("**Experimental model output**")
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Predicted class", explanation["prediction"])
    metric2.metric("Model score", f"{explanation['confidence'] * 100:.2f}%")
    metric3.metric("Patches evaluated", explanation["patches_evaluated"])
    source_image = st.session_state.get("aurelis_occlusion_source")
    if source_image is not None:
        st.image(source_image, caption="Original input image (resized for the model).", use_container_width=True)
    st.image(explanation["heatmap_image"], caption="Signed occlusion sensitivity map (red: score decreased when hidden; blue: score increased when hidden).", use_container_width=True)
    st.image(explanation["overlay_image"], caption="Occlusion sensitivity overlay on the resized input image.", use_container_width=True)
    st.info(explanation["explanation_note"])

st.divider()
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
            if st.button("Calculate Calibration & Threshold Metrics"):
                labels, probabilities = parse_probability_csv(calibration_payload,
                    label_column=label_column, probability_column=probability_column)
                report = calculate_calibration(labels, probabilities, n_bins=bins, threshold=threshold)
                sweep = threshold_sweep(labels, probabilities)
                st.session_state["aurelis_calibration_report"] = report
                st.session_state["aurelis_calibration_sweep"] = sweep
                st.session_state["aurelis_calibration_signature"] = calibration_signature
    except (UnicodeDecodeError, ValueError, csv.Error) as error:
        st.error(f"Unable to read calibration data: {error}")

calibration_report = st.session_state.get("aurelis_calibration_report")
calibration_sweep = st.session_state.get("aurelis_calibration_sweep")
if calibration_signature != st.session_state.get("aurelis_calibration_signature"):
    calibration_report = None
    calibration_sweep = None
if calibration_report and calibration_sweep:
    st.markdown("**Calibration summary from uploaded labelled rows**")
    cal1, cal2, cal3 = st.columns(3)
    cal1.metric("Observations", calibration_report["n"])
    cal2.metric("Brier score", f"{calibration_report['brier_score']:.4f}")
    cal3.metric("ECE", f"{calibration_report['ece']:.4f}")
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
    st.markdown("**Threshold sweep (0.00–1.00)**")
    sweep_frame = pd.DataFrame(calibration_sweep)
    st.line_chart(sweep_frame.set_index("threshold")[["accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy"]])
    st.dataframe(sweep_frame[["threshold", "tp", "fp", "tn", "fn", "accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy"]], use_container_width=True, hide_index=True)
    st.download_button("Download threshold sweep (CSV)", data=threshold_results_to_csv(calibration_sweep),
        file_name="aurelis_threshold_sweep.csv", mime="text/csv")
    st.info(calibration_report["warning"])

st.divider()
st.caption("AURELIS | Educational and research purposes only. Not a medical device or diagnostic system. Uploaded images are processed in memory by the batch feature.")
