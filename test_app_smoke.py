from streamlit.testing.v1 import AppTest


def _click(app, key):
    button = next(button for button in app.button if button.key == key)
    button.click().run()
    assert not app.exception


def _uploader_labels(app):
    return {uploader.label for uploader in app.get("file_uploader")}


def test_aurelis_has_six_connected_pages_with_isolated_feature_controls():
    app = AppTest.from_file("app.py", default_timeout=45).run()
    assert not app.exception
    assert app.title[0].value == "AURELIS"
    assert app.session_state["aurelis_page"] == "home"
    assert len(app.get("file_uploader")) == 0

    nav_keys = {
        "aurelis_nav_home",
        "aurelis_nav_upload",
        "aurelis_nav_explainability",
        "aurelis_nav_calibration",
        "aurelis_nav_reports",
        "aurelis_nav_research",
    }
    assert nav_keys.issubset({button.key for button in app.button})

    # Home cards open their own page directly.
    _click(app, "aurelis_home_open_upload")
    assert app.session_state["aurelis_page"] == "upload"
    assert {u.label for u in app.get("file_uploader")} == {
        "Upload Chest X-ray images or ZIP archives"
    }
    assert "Experimental Explainable AI" not in {item.value for item in app.subheader}
    assert "Experimental Model Calibration & Threshold Explorer" not in {
        item.value for item in app.subheader
    }

    # The top navigation switches pages rather than scrolling to another section.
    _click(app, "aurelis_nav_explainability")
    assert app.session_state["aurelis_page"] == "explainability"
    assert _uploader_labels(app) == {
        "Upload one image for an occlusion sensitivity map"
    }
    assert "Image analysis workspace" not in {item.value for item in app.subheader}

    _click(app, "aurelis_nav_calibration")
    assert app.session_state["aurelis_page"] == "calibration"
    assert len(app.get("file_uploader")) == 1
    assert any("labelled prediction CSV" in label for label in _uploader_labels(app))
    assert "Experimental Explainable AI" not in {item.value for item in app.subheader}

    _click(app, "aurelis_nav_reports")
    assert app.session_state["aurelis_page"] == "reports"
    assert len(app.get("file_uploader")) == 0
    assert "Automated Research Report Generator" in {
        item.value for item in app.subheader
    }
    assert "Generate PDF + CSV + JSON report package" in {
        button.label for button in app.button
    }

    _click(app, "aurelis_nav_research")
    assert app.session_state["aurelis_page"] == "research"
    assert len(app.get("file_uploader")) == 4
    assert "Research tools" in {item.value for item in app.subheader}
    assert "Upload Chest X-ray images or ZIP archives" not in _uploader_labels(app)

    # Home always returns to the overview and hides every feature input.
    _click(app, "aurelis_nav_home")
    assert app.session_state["aurelis_page"] == "home"
    assert len(app.get("file_uploader")) == 0
    assert "Use AURELIS  →" not in {button.label for button in app.button}
    assert "Open Image analysis  →" in {button.label for button in app.button}
