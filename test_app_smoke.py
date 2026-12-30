from streamlit.testing.v1 import AppTest


def test_streamlit_app_hides_public_benchmark_and_keeps_core_sections():
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    assert app.title[0].value == "AURELIS"
    subheaders = {element.value for element in app.subheader}
    assert "Experimental Chest X-ray Classification" in subheaders
    assert "Experimental Explainable AI" in subheaders
    assert "AURELIS Foundation Model Lab" not in subheaders
    assert "Download Foundation Model Lab experiment summary (JSON)" not in {button.label for button in app.get("download_button")}
    assert any("not for diagnosis, treatment, or medical triage" in warning.value for warning in app.warning)
    rendered_text = " ".join(
        [element.value for element in app.markdown]
        + [element.value for element in app.caption]
        + [element.value for element in app.subheader]
    )
    assert "83.65%" not in rendered_text
    assert "78.38%" not in rendered_text
    assert "no longer an untouched confirmatory holdout" not in rendered_text
    assert "Experimental Model Calibration & Threshold Explorer" in subheaders
    assert "Automated Research Report Generator" in subheaders
    assert "Generate PDF + CSV + JSON report package" in {button.label for button in app.button}
    assert "Run Offline ViT Research Inference" in {button.label for button in app.button}
    assert "Compare Foundation Representations" in {button.label for button in app.button}
    uploaders = app.get("file_uploader")
    assert len(uploaders) == 7
    assert {u.label for u in uploaders} == {
        "Upload Chest X-ray images or ZIP archives",
        "Upload one image for an occlusion sensitivity map",
        "Upload labelled prediction CSV",
        "Upload image for ViT ONNX research inference",
        "Upload fine-tuned ViT ONNX model",
        "Upload matching ViT ONNX export metadata JSON",
        "Upload two or more foundation linear-probe JSON reports",
    }
