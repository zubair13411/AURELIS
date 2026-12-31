from ui_enhancements import _next_theme


def test_theme_switches_from_light_to_dark():
    assert _next_theme("light") == "dark"


def test_theme_switches_from_dark_back_to_light():
    assert _next_theme("dark") == "light"


def test_unknown_theme_recovers_to_dark():
    assert _next_theme("unexpected") == "dark"
