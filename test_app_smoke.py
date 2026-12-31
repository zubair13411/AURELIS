from streamlit.testing.v1 import AppTest


def test_aurelis_opens_on_overview_before_workspace_tools():
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    assert app.title[0].value == "AURELIS"
    assert "Use AURELIS  →" in {button.label for button in app.button}
    assert len(app.get("file_uploader")) == 0
    landing_text = " ".join(
        [element.value for element in app.markdown]
        + [element.value for element in app.caption]
    )
    assert "Thoughtful tools" in landing_text
    assert "aurelis-feature-grid" in landing_text
    assert "HOW IT WORKS" in landing_text
    assert "WHY AURELIS" in landing_text

    enter_button = next(button for button in app.button if button.key == "aurelis_enter_workspace")
    enter_button.click().run()
    assert not app.exception
    assert "Medical Imaging Research Workspace" in {element.value for element in app.subheader}
    subheaders = {element.value for element in app.subheader}
    assert "Experimental Explainable AI" in subheaders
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

    back_button = next(button for button in app.button if button.key == "aurelis_back_to_overview")
    back_button.click().run()
    assert not app.exception
    assert len(app.get("file_uploader")) == 0
    assert "Use AURELIS  →" in {button.label for button in app.button}
