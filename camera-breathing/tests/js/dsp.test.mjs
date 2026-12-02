// Unit tests of the live demo's signal processing (node --test tests/js).
// tests/test_demo.py runs them and also compares the functions with the Python versions.
import assert from "node:assert/strict";
import test from "node:test";

import * as dsp from "../../demo/dsp.js";

const sine = (hz, fs, seconds, phase = 0) =>
  Float64Array.from({ length: Math.round(fs * seconds) }, (_, i) => Math.sin(2 * Math.PI * hz * i / fs + phase));

test("FFT of a cosine puts its energy in one bin", () => {
  const n = 64;
  const re = Float64Array.from({ length: n }, (_, i) => Math.cos(2 * Math.PI * 5 * i / n));
  const im = new Float64Array(n);
  dsp.fft(re, im);
  assert.ok(Math.abs(re[5] - n / 2) < 1e-9 && Math.abs(re[n - 5] - n / 2) < 1e-9);
  assert.ok(Math.abs(re[4]) < 1e-9 && Math.abs(im[6]) < 1e-9);
});

test("breathing and heart rate of clean sinusoids", () => {
  const breath = dsp.analyzeWindow(sine(0.25, 30, 30), 30, dsp.BREATHING.band);
  assert.ok(Math.abs(breath.hz * 60 - 15) < 0.05, `${breath.hz * 60}`);
  assert.ok(breath.snrDb > 10);
  const heart = dsp.analyzeWindow(sine(1.2, 30, 10), 30, dsp.HEART.band);
  assert.ok(Math.abs(heart.hz * 60 - 72) < 0.2, `${heart.hz * 60}`);
});

test("a flat or too short window has no estimate", () => {
  assert.equal(dsp.analyzeWindow(new Float64Array(300).fill(2), 30, dsp.BREATHING.band).hz, null);
  assert.equal(dsp.analyzeWindow(sine(0.25, 30, 0.4), 30, dsp.BREATHING.band).hz, null);
});

test("the band's upper edge stays below the Nyquist frequency", () => {
  assert.deepEqual(dsp.effectiveBand([0.7, 3.0], 5), [0.7, 2.375]);
  assert.equal(dsp.effectiveBand([0.7, 3.0], 1), null);
});

test("global flow recovers a sub-pixel vertical shift of a texture", () => {
  const w = 48, h = 40;
  const tex = (y, x) => 100 + 30 * Math.sin(x / 3.1) * Math.cos(y / 2.3) + 20 * Math.sin((x + y) / 4.7);
  const a = Float64Array.from({ length: w * h }, (_, i) => tex(Math.floor(i / w), i % w));
  const b = Float64Array.from({ length: w * h }, (_, i) => tex(Math.floor(i / w) - 0.3, i % w));
  const { dy, dx } = dsp.globalFlow(a, b, w, h);
  assert.ok(Math.abs(dy - 0.3) < 0.02, `${dy}`);
  assert.ok(Math.abs(dx) < 0.02, `${dx}`);
});

test("POS turns a green-dominated pulse into the heart rate", () => {
  const fs = 30;
  const pulse = sine(1.25, fs, 10);
  const rgb = Array.from(pulse, (p) => [200 + 0.33 * p, 150 + 0.77 * p, 120 + 0.53 * p]);
  const signal = dsp.pos(rgb, fs, dsp.HEART.posWindowS);
  const { hz } = dsp.analyzeWindow(signal, fs, dsp.HEART.band);
  assert.ok(Math.abs(hz * 60 - 75) < 0.5, `${hz * 60}`);
});

test("uneven frame times are resampled to a uniform grid", () => {
  const t = [0, 0.03, 0.07, 0.1];
  const v = [0, 3, 7, 10];
  assert.deepEqual(Array.from(dsp.resampleUniform(t, v, 20)), [0, 5, 10]);
});
