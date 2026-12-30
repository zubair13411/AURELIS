import streamlit as st
from PIL import Image, UnidentifiedImageError

from batch_inference import results_to_csv, run_batch_inference
from explainability import compute_occlusion_explanation
from inference import load_session


st.set_page_config(
    page_title="AURELIS | Research Prototype",
    page_icon="🩺",
    layout="centered",
)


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

st.markdown(
    "Upload one or more chest X-ray images, or a ZIP archive containing images, "
    "to explore experimental machine-learning outputs."
)

uploaded_files = st.file_uploader(
    "Upload Chest X-ray images or ZIP archives",
    type=["jpg", "jpeg", "png", "zip"],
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

    st.dataframe(
        [
            {
                "Source": item["source_file"],
                "Image": item["image_file"],
                "Status": item["status"],
                "Experimental output": item["prediction"],
                "Model score": (
                    f"{item['confidence'] * 100:.2f}%"
                    if item["confidence"] is not None else ""
                ),
                "Error": item["error"],
            }
            for item in results
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Download batch results (CSV)",
        data=results_to_csv(results),
        file_name="aurelis_batch_results.csv",
        mime="text/csv",
    )
    if st.button("Clear batch results"):
        st.session_state.pop("aurelis_batch_results", None)
        st.rerun()

st.divider()
st.subheader("Experimental Explainable AI")
st.caption(
    "Occlusion sensitivity: image patches are replaced with the image-channel mean, "
    "and changes in the selected model score are visualized. This is not a clinical finding."
)

explain_file = st.file_uploader(
    "Upload one image for an occlusion sensitivity map",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False,
    key="aurelis_explain_image",
)

patch_size = st.select_slider(
    "Occlusion patch size (pixels)",
    options=[16, 24, 32, 48, 64],
    value=32,
)
stride_options = [value for value in [16, 24, 32] if value <= patch_size]
stride = st.select_slider(
    "Occlusion stride (pixels)",
    options=stride_options,
    value=min(16, max(stride_options)),
)
target_choice = st.selectbox(
    "Class to explain",
    options=["Predicted class", "NORMAL", "PNEUMONIA"],
)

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
            session = get_model_session()
            explanation = compute_occlusion_explanation(
                session,
                research_image,
                target_class=None if target_choice == "Predicted class" else target_choice,
                patch_size=patch_size,
                stride=stride,
            )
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
    st.image(
        explanation["heatmap_image"],
        caption="Signed occlusion sensitivity map (red: score decreased when hidden; blue: score increased when hidden).",
        use_container_width=True,
    )
    st.image(
        explanation["overlay_image"],
        caption="Occlusion sensitivity overlay on the resized input image.",
        use_container_width=True,
    )
    st.info(explanation["explanation_note"])

st.divider()
st.caption(
    "AURELIS | Educational and research purposes only. "
    "Not a medical device or diagnostic system. Uploaded images are processed in memory by the batch feature."
)
