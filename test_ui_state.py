from ui_enhancements import _next_theme


def test_theme_switches_from_light_to_dark():
    assert _next_theme("light") == "dark"


def test_theme_switches_from_dark_back_to_light():
    assert _next_theme("dark") == "light"


def test_unknown_theme_recovers_to_dark():
    assert _next_theme("unexpected") == "dark"


def test_landing_overview_includes_features_and_how_it_works():
    from pathlib import Path

    source = Path("ui_enhancements.py").read_text(encoding="utf-8")
    assert "def render_landing_overview()" in source
    assert "aurelis-feature-grid" in source
    assert "WHY AURELIS" in source
    assert "HOW IT WORKS" in source
    assert "Cormorant Garamond" in source
