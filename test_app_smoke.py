from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_all_five_research_feature_sections():
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    assert app.title[0].value == "AURELIS"
    rendered_text = "\n".join(element.value for element in app.markdown)
    assert "Experimental Explainable AI" in rendered_text
    assert "Experimental Model Calibration & Threshold Explorer" in rendered_text
    assert "Automated Research Report Generator" in rendered_text
    button_labels = {button.label for button in app.button}
    assert "Run Experimental Batch Analysis" in button_labels
    assert "Generate Occlusion Sensitivity Map" in button_labels
    assert "Calculate Calibration & Threshold Metrics" in button_labels
    assert "Generate PDF + CSV + JSON report package" in button_labels
