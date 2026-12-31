from streamlit.testing.v1 import AppTest


def _click(app, key):
    button = next(button for button in app.button if button.key == key)
    button.click().run()
    assert not app.exception


def _uploader_labels(app):
    return {uploader.label for uploader in app.get("file_uploader")}


def test_aurelis_has_home_and_six_isolated_feature_pages():
    app = AppTest.from_file("app.py", default_timeout=45).run()
    assert not app.exception
    assert app.title[0].value == "AURELIS"
    assert app.session_state["aurelis_page"] == "home"
    assert "aurelis_demo_open" in {button.key for button in app.button}
    assert len(app.get("file_uploader")) == 0

    nav_keys = {
        "aurelis_nav_home",
        "aurelis_nav_upload",
        "aurelis_nav_explainability",
        "aurelis_nav_calibration",
        "aurelis_nav_reports",
        "aurelis_nav_vit",
        "aurelis_nav_research",
    }
    assert nav_keys.issubset({button.key for button in app.button})

    # Home cards launch the chosen feature directly.
    assert "Open ViT inference  →" in {button.label for button in app.button}
    _click(app, "aurelis_home_open_upload")
    assert app.session_state["aurelis_page"] == "upload"
    assert _uploader_labels(app) == {"Upload Chest X-ray images or ZIP archives"}
    assert "Experimental Explainable AI" not in {item.value for item in app.subheader}

    _click(app, "aurelis_nav_explainability")
    assert app.session_state["aurelis_page"] == "explainability"
    assert _uploader_labels(app) == {"Upload one image for an occlusion sensitivity map"}
    assert "Image analysis workspace" not in {item.value for item in app.subheader}

    _click(app, "aurelis_nav_calibration")
    assert app.session_state["aurelis_page"] == "calibration"
    assert len(app.get("file_uploader")) == 1
    assert any("labelled prediction CSV" in label for label in _uploader_labels(app))
    assert "Experimental Explainable AI" not in {item.value for item in app.subheader}

    _click(app, "aurelis_nav_reports")
    assert app.session_state["aurelis_page"] == "reports"
    assert len(app.get("file_uploader")) == 0
    assert "Automated Research Report Generator" in {item.value for item in app.subheader}
    assert "Generate PDF + CSV + JSON report package" in {
        button.label for button in app.button
    }

    # Offline ViT inference is its own feature page, separate from foundation research.
    _click(app, "aurelis_nav_vit")
    assert app.session_state["aurelis_page"] == "vit"
    assert len(app.get("file_uploader")) == 3
    assert "Offline ViT ONNX Research Inference" in {
        item.value for item in app.subheader
    }
    assert "Upload two or more foundation linear-probe JSON reports" not in _uploader_labels(app)

    _click(app, "aurelis_nav_research")
    assert app.session_state["aurelis_page"] == "research"
    assert _uploader_labels(app) == {
        "Upload two or more foundation linear-probe JSON reports"
    }
    assert "Foundation model research" in {item.value for item in app.subheader}
    assert "Upload image for ViT ONNX research inference" not in _uploader_labels(app)

    # Home always returns to the overview and hides every feature input.
    _click(app, "aurelis_nav_home")
    assert app.session_state["aurelis_page"] == "home"
    assert len(app.get("file_uploader")) == 0
    assert "Open Image analysis  →" in {button.label for button in app.button}


def test_aurelis_brand_mark_rotates_only_during_upward_scroll():
    import inspect

    from ui_enhancements import (
        _BASE_CSS,
        _BRAND_SCROLL_SCRIPT,
        render_ui_foundation,
    )

    assert ".aurelis-brand-mark.is-scrolling-up" in _BASE_CSS
    assert "@keyframes aurelis-brand-rotation" in _BASE_CSS
    assert "prefers-reduced-motion" in _BASE_CSS
    assert "var movingUp = delta < 0;" in _BRAND_SCROLL_SCRIPT
    assert "aurelisBrandScroll" in _BRAND_SCROLL_SCRIPT
    assert "420" in _BRAND_SCROLL_SCRIPT
    assert "_BRAND_SCROLL_SCRIPT" in inspect.getsource(render_ui_foundation)


def test_aurelis_header_uses_the_uploaded_brand_mark_asset():
    from pathlib import Path

    asset = Path("assets/aurelis-brand-mark.webp")
    source = Path("app.py").read_text(encoding="utf-8")
    styles = Path("ui_enhancements.py").read_text(encoding="utf-8")

    assert asset.is_file() and asset.stat().st_size > 1000
    assert "aurelis-brand-image" in source
    assert "data:image/webp;base64," in source
    assert ".aurelis-brand-image" in styles



def test_aurelis_result_explanation_helpers_are_connected_to_both_workspaces():
    from pathlib import Path

    app_source = Path("app.py").read_text(encoding="utf-8")
    demo_source = Path("demo_workspace.py").read_text(encoding="utf-8")
    assert "explain_batch_results" in app_source
    assert "explain_occlusion" in app_source
    assert "explain_calibration" in app_source
    assert "explain_foundation_comparison" in app_source
    assert "explain_probabilities" in demo_source
    assert "explain_batch_results" in demo_source
    assert "explain_occlusion" in demo_source
    assert "explain_calibration" in demo_source
    assert 'render_live_literature_context("FOUNDATION")' in demo_source



def test_workspace_has_one_header_theme_switch_and_no_sidebar_toggle():
    from pathlib import Path

    app_source = Path("app.py").read_text(encoding="utf-8")
    ui_source = Path("ui_enhancements.py").read_text(encoding="utf-8")

    assert 'st.session_state.setdefault("aurelis_theme", "dark")' in app_source
    assert "render_theme_toggle()" in app_source
    assert "render_sidebar_navigation()" not in app_source
    assert "Switch to dark mode" not in ui_source
    assert "Switch to light mode" not in ui_source
    assert 'label = "☼  LIGHT MODE" if current_theme == "dark" else "◐  DARK MODE"' in ui_source
    assert '[data-testid="stSidebarCollapsedControl"] { display: none !important; }' in ui_source



def test_workspace_navigation_uses_one_callback_rerun():
    import inspect
    from pathlib import Path
    from ui_enhancements import render_top_navigation

    source = inspect.getsource(render_top_navigation)
    app_source = Path("app.py").read_text(encoding="utf-8")

    assert "on_click=_select_workspace_page" in source
    assert "st.rerun()" not in source
    assert "on_click=_open_demo" in app_source
    assert "on_click=_clear_batch_results" in app_source
    assert "st.rerun()" not in app_source
    assert "from demo_workspace import render_demo_workspace" in app_source



def test_heavy_feature_modules_are_lazy_loaded_after_navigation():
    from pathlib import Path

    source = Path("app.py").read_text(encoding="utf-8").split("st.set_page_config(", 1)[0]
    assert "import pandas as pd" not in source
    assert "from PIL import" not in source
    assert "from demo_workspace import render_demo_workspace" not in source
    assert "from batch_inference import" not in source
    assert "from reports import" not in source



def test_navigation_and_home_hero_avoid_duplicate_work():
    from ui_enhancements import _INTERACTION_SCRIPT, _THREE_HERO

    assert "setInterval" not in _INTERACTION_SCRIPT
    assert "royal_esplanade_1k.hdr" not in _THREE_HERO
    assert "antialias:false" in _THREE_HERO
    assert "Math.min(window.devicePixelRatio||1,1.25)" in _THREE_HERO
    assert "1000/30" in _THREE_HERO
    assert "animate(performance.now())" in _THREE_HERO
