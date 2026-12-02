"""analysis/summary.py helpers (no data needed)."""

import importlib.util

from conftest import PROJECT_DIR

spec = importlib.util.spec_from_file_location("summary", PROJECT_DIR / "analysis" / "summary.py")
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def test_settings_map_to_ladders_and_rungs():
    assert summary.ladder_of("x264_crf18") == "x264_crf"
    assert summary.ladder_of("x265_br125") == "x265_bitrate"
    assert [summary.rung(s) for s in ("source", "x265_crf43", "x264_br2000")] == [
        "none",
        "43",
        "2000",
    ]


def test_end_labels_are_spread_apart():
    assert summary.spread_labels([43.4, 44.9, 100.0]) == [43.4, 49.4, 100.0]
    assert summary.spread_labels([10.0, 50.0]) == [10.0, 50.0]


def test_deltas_and_percentages_are_formatted_with_their_interval():
    d = {"delta": -0.172, "ci": [-0.283, -0.061], "significant": True}
    assert summary.delta(d) == "-17.2 [-28.3, -6.1]*"
    assert summary.pct({"value": 0.5, "ci": [0.4, 0.6]}) == "50.0 [40.0, 60.0]"
