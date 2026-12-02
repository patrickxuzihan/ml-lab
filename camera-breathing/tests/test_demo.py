"""The live demo's JavaScript (demo/dsp.js) against the Python implementation it rewrites.

Runs the JavaScript unit tests (tests/js) and feeds the same synthetic inputs to both
implementations: the band-pass filter, the rate estimator, the global flow, POS and the
measurement regions must agree. Skipped when Node.js is not installed.
"""

import json
import shutil
import subprocess

import numpy as np
import pytest
from conftest import PROJECT_DIR

from breathing import pipeline, rate, roi, signals
from breathing.synth import SynthSpec, synth_landmarks

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
DSP = (PROJECT_DIR / "demo" / "dsp.js").as_uri()
PROTOCOL = pipeline.load_protocol()


def run_js(body: str, data) -> object:
    """Run `body` (an async function of `data` and `dsp`) in Node and return its result."""
    script = (
        f'import * as dsp from "{DSP}";\n'
        "let input = '';\n"
        "for await (const chunk of process.stdin) input += chunk;\n"
        f"const run = async (data, dsp) => {{ {body} }};\n"
        "process.stdout.write(JSON.stringify(await run(JSON.parse(input), dsp)));\n"
    )
    out = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        input=json.dumps(data),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def test_javascript_unit_tests_pass():
    out = subprocess.run(
        [NODE, "--test", str(PROJECT_DIR / "tests" / "js" / "dsp.test.mjs")],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stdout + out.stderr


def signals_for_estimator():
    rng = np.random.default_rng(0)
    cases = []
    for fs, seconds, band in ((30.0, 30, (0.1, 0.7)), (29.7, 20, (0.1, 0.7)),
                              (30.0, 10, (0.7, 3.0)), (5.0, 10, (0.7, 3.0))):  # fmt: skip
        t = np.arange(int(fs * seconds)) / fs
        f = rng.uniform(band[0] + 0.05, min(band[1], 0.45 * fs) - 0.05)
        x = np.sin(2 * np.pi * f * t) + 0.02 * t + rng.normal(0, 0.8, t.size)
        cases.append({"x": x.tolist(), "fs": fs, "band": list(band), "ref": f})
    return cases


def test_band_pass_and_rate_estimates_match_python():
    cases = signals_for_estimator()
    js = run_js(
        "return data.map(({x, fs, band, ref}) => {"
        "  const eff = dsp.effectiveBand(band, fs);"
        "  const sos = dsp.butterBandpassSos(eff[0], eff[1], fs);"
        "  const filtered = dsp.sosfiltfilt(sos, dsp.linearDetrend(Float64Array.from(x)));"
        "  const est = dsp.analyzeWindow(Float64Array.from(x), fs, band, ref);"
        "  return {filtered: Array.from(filtered), hz: est.hz, snr: est.snrDb};"
        "});",
        cases,
    )
    kwargs = pipeline.rate_kwargs(PROTOCOL)
    for case, out in zip(cases, js, strict=True):
        x, fs = np.array(case["x"]), case["fs"]
        band = rate.effective_band(tuple(case["band"]), fs)
        filtered = rate.bandpass(rate.signal.detrend(x), fs, *band)
        np.testing.assert_allclose(out["filtered"], filtered, rtol=1e-7, atol=1e-9)
        hz, snr = rate.analyze_window(x, fs, tuple(case["band"]), case["ref"], **kwargs)
        assert out["hz"] == pytest.approx(hz, abs=1e-9)
        assert out["snr"] == pytest.approx(snr, abs=1e-6)


def test_global_flow_and_pos_match_python():
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:30, 0:40]
    base = 100 + 30 * np.sin(xx / 3.1) * np.cos(yy / 2.3) + rng.normal(0, 2, xx.shape)
    shifted = 100 + 30 * np.sin(xx / 3.1) * np.cos((yy - 0.4) / 2.3) + rng.normal(0, 2, xx.shape)
    rgb = 150 + rng.normal(0, 1, (90, 3)) + np.sin(np.arange(90) / 4)[:, None] * [0.3, 0.8, 0.5]
    js = run_js(
        "const [h, w] = data.shape;"
        "const flow = dsp.globalFlow(Float64Array.from(data.a), Float64Array.from(data.b), w, h);"
        "return {flow, pos: Array.from(dsp.pos(data.rgb, 30, 1.6))};",
        {
            "shape": list(base.shape),
            "a": base.ravel().tolist(),
            "b": shifted.ravel().tolist(),
            "rgb": rgb.tolist(),
        },  # fmt: skip
    )
    dy, dx = signals.global_flow(base, shifted)
    assert js["flow"]["dy"] == pytest.approx(dy, abs=1e-9)
    assert js["flow"]["dx"] == pytest.approx(dx, abs=1e-9)
    np.testing.assert_allclose(js["pos"], signals.pos(rgb, 30.0, 1.6), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("hide_shoulders", [False, True])
def test_regions_match_python(hide_shoulders):
    spec = SynthSpec(height=240, width=320, face_center_frac=(0.3, 0.5))
    rng = np.random.default_rng(2)
    samples = np.repeat(synth_landmarks(spec)[None], 9, axis=0)
    samples[:, :, :2] += rng.normal(0, 0.003, samples[:, :, :2].shape)
    if hide_shoulders:
        samples[:, [roi.LEFT_SHOULDER, roi.RIGHT_SHOULDER], 2] = 0.0
    js = run_js(
        "return dsp.measurementRegions(data.samples, 320, 240);",
        {"samples": np.nan_to_num(samples, nan=-1.0).tolist()},
    )
    boxes, info = roi.measurement_regions(samples, 320, 240)
    assert js["shoulder"] == (list(boxes["shoulder"]) if boxes["shoulder"] else None)
    assert js["face"] == (list(boxes["face"]) if boxes["face"] else None)
    assert js["shoulderSource"] == info["shoulder_source"]
