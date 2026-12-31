import inspect

import demo_workspace
from demo_workspace import (
    CLASS_NAMES,
    DATASET_CITATION,
    DATASET_LICENSE,
    DEMO_CASE_IDS,
    DEMO_PAGES,
)


def test_demo_has_an_overview_and_six_separate_feature_pages():
    assert DEMO_PAGES == (
        ("overview", "Overview"),
        ("image", "Image analysis"),
        ("explainability", "Explainability"),
        ("calibration", "Calibration"),
        ("reports", "Reports"),
        ("vit", "ViT inference"),
        ("foundation", "Foundation"),
    )
    assert len([page for page in DEMO_PAGES if page[0] != "overview"]) == 6


def test_demo_sample_selection_and_class_order_match_the_model_task():
    assert DEMO_CASE_IDS == (0, 7, 8)
    assert CLASS_NAMES == ("NORMAL", "PNEUMONIA")


def test_demo_license_and_original_citation_are_present():
    assert DATASET_LICENSE == "CC BY 4.0"
    assert "Mendeley Data" in DATASET_CITATION
    assert "10.17632/rscbjbr9sj.2" in DATASET_CITATION



def test_demo_uses_explanatory_copy_instead_of_repeated_disclaimer_blocks():
    source = inspect.getsource(demo_workspace)
    assert "_disclaimer" not in source
    assert "AURELIS research prototype" in source
    assert "reliability diagram compares" in source
    assert '"probabilities"' in source
    assert "not clinically validated" not in source
    assert "must not be used for diagnosis" not in source



def test_demo_navigation_uses_single_callback_rerun():
    from pathlib import Path

    source = Path("demo_workspace.py").read_text(encoding="utf-8")
    assert "on_click=_exit_demo" in source
    assert "on_click=_select_demo_page" in source
    assert "st.rerun()" not in source
