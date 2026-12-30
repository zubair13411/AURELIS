import streamlit as st

from batch_inference import results_to_csv, run_batch_inference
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
    "Model outputs are not medical advice."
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
st.caption(
    "AURELIS | Educational and research purposes only. "
    "Not a medical device or diagnostic system. Uploaded images are processed in memory by this feature."
)
