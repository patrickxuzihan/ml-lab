"""analysis/deep_analysis.py helpers on hand-made inputs (no data needed)."""

import importlib.util

from conftest import PROJECT_DIR

spec = importlib.util.spec_from_file_location(
    "deep_analysis", PROJECT_DIR / "analysis" / "deep_analysis.py"
)
da = importlib.util.module_from_spec(spec)
spec.loader.exec_module(da)


def test_settings_map_to_their_ladder_and_rung():
    assert da.ladder_of("x264_crf43") == "x264_crf"
    assert da.ladder_of("x265_br125") == "x265_bitrate"
    assert da.ladder_of("source") is None
    assert [da.rung_label(s) for s in ("source", "x264_crf0", "x265_br2000")] == [
        "none",
        "0",
        "2000",
    ]


def test_a_crop_that_ends_above_the_mouth_cuts_the_face_box():
    crop = [10, 110, 20, 120]  # side 100
    assert da.face_cut({"boxes": {"face": [40, 100, 30, 70]}}, crop)  # face box to the bottom
    assert not da.face_cut({"boxes": {"face": [40, 90, 30, 70]}}, crop)
    assert not da.face_cut({"boxes": {"face": None}}, crop)


def test_percent_cells_with_a_ci_or_a_seed_range():
    assert da._pct({"value": 0.5, "ci": [0.4, 0.6]}) == "50.0 [40.0, 60.0]"
    assert da._pct({"mean": 0.9, "min": 0.8, "max": 1.0}) == "90.0 [80.0, 100.0]"
    assert da._pct(None) == "–"
