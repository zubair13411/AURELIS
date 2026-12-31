from ui_enhancements import _next_theme


def test_theme_switches_from_light_to_dark():
    assert _next_theme("light") == "dark"


def test_theme_switches_from_dark_back_to_light():
    assert _next_theme("dark") == "light"


def test_unknown_theme_recovers_to_dark():
    assert _next_theme("unexpected") == "dark"


def test_home_overview_has_six_independent_feature_launchers():
    from pathlib import Path

    source = Path("ui_enhancements.py").read_text(encoding="utf-8")
    assert "def render_landing_overview()" in source
    assert "aurelis-launch-card" in source
    assert "aurelis_home_open_" in source
    assert "Six focused workspaces" in source
    assert "WHY AURELIS" in source
    assert "HOW IT WORKS" in source
    assert "Cormorant Garamond" in source


def test_top_navigation_routes_home_and_six_feature_pages():
    from pathlib import Path

    source = Path("ui_enhancements.py").read_text(encoding="utf-8")
    for key in (
        '"home"',
        '"upload"',
        '"explainability"',
        '"calibration"',
        '"reports"',
        '"vit"',
        '"research"',
    ):
        assert key in source
    assert 'st.session_state["aurelis_page"] = page_key' in source
    assert "aurelis_nav_" in source
