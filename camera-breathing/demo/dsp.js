// Signal processing of the live demo: the project's evaluation protocol (configs/protocol.yaml)
// rewritten in plain JavaScript, so that the browser measures exactly as the experiments did.
// Pure functions only; tests/js/dsp.test.mjs and tests/test_demo.py check them against the
// Python implementation (src/breathing/rate.py, signals.py, roi.py).

export const BREATHING = { band: [0.1, 0.7], windowS: 30 }; // M1
export const HEART = { band: [0.7, 3.0], windowS: 10, posWindowS: 1.6 }; // M3
export const RATE = { order: 2, minNfft: 4096, maxNyquistFrac: 0.95, snrHalfWidthBins: 2 };

// ---------------------------------------------------------------------------------------
// Small complex arithmetic

const c = (re, im = 0) => ({ re, im });
const add = (a, b) => c(a.re + b.re, a.im + b.im);
const sub = (a, b) => c(a.re - b.re, a.im - b.im);
const mul = (a, b) => c(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
const div = (a, b) => {
  const d = b.re * b.re + b.im * b.im;
  return c((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d);
};
const abs = (a) => Math.hypot(a.re, a.im);
// Principal square root.
const csqrt = (a) => {
  const r = abs(a);
  const im = Math.sqrt(Math.max(0, (r - a.re) / 2));
  return c(Math.sqrt(Math.max(0, (r + a.re) / 2)), a.im < 0 ? -im : im);
};

// ---------------------------------------------------------------------------------------
// Rate estimation (rate.py)

/** In-place radix-2 FFT of (re, im); the length must be a power of two. */
export function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < len / 2; k++) {
        const wr = Math.cos(ang * k);
        const wi = Math.sin(ang * k);
        const xr = re[i + k + len / 2] * wr - im[i + k + len / 2] * wi;
        const xi = re[i + k + len / 2] * wi + im[i + k + len / 2] * wr;
        re[i + k + len / 2] = re[i + k] - xr;
        im[i + k + len / 2] = im[i + k] - xi;
        re[i + k] += xr;
        im[i + k] += xi;
      }
    }
  }
}

/** Least-squares linear detrend (scipy.signal.detrend, type "linear"). */
export function linearDetrend(x) {
  const n = x.length;
  if (n < 2) return Float64Array.from(x, () => 0);
  const mt = (n - 1) / 2;
  let mx = 0;
  for (const v of x) mx += v;
  mx /= n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - mt) * (x[i] - mx);
    den += (i - mt) * (i - mt);
  }
  const slope = num / den;
  return Float64Array.from(x, (v, i) => v - (mx + slope * (i - mt)));
}

/**
 * Butterworth band-pass as second-order sections, built like scipy.signal.butter(order,
 * [low, high], "bandpass", fs=fs, output="sos"): analog prototype, band-pass transform,
 * bilinear transform, and scipy's section order and zero pairing. Each section is
 * [b0, b1, b2, 1, a1, a2].
 */
export function butterBandpassSos(low, high, fs, order = 2) {
  const warp = (f) => 4 * Math.tan((Math.PI * (2 * f) / fs) / 2);
  const w1 = warp(low);
  const w2 = warp(high);
  const bw = w2 - w1;
  const wo = Math.sqrt(w1 * w2);
  const proto = [];
  for (let m = -order + 1; m < order; m += 2) {
    const ang = (Math.PI * m) / (2 * order);
    proto.push(c(-Math.cos(ang), -Math.sin(ang)));
  }
  const poles = [];
  for (const sign of [1, -1]) {
    for (const p of proto) {
      const pl = mul(p, c(bw / 2));
      const root = csqrt(sub(mul(pl, pl), c(wo * wo)));
      poles.push(sign > 0 ? add(pl, root) : sub(pl, root));
    }
  }
  const fs2 = c(4);
  const zPoles = poles.map((p) => div(add(fs2, p), sub(fs2, p)));
  let den = c(1);
  for (const p of poles) den = mul(den, sub(fs2, p));
  const gain = Math.pow(bw, order) * div(c(Math.pow(4, order)), den).re;
  const zeros = [...Array(order).fill(1), ...Array(order).fill(-1)];
  // Conjugate pairs; scipy pairs the pole closest to the unit circle with its nearest
  // zeros first and puts that section last, with the gain in the first section.
  const pairs = zPoles.filter((p) => p.im > 0);
  if (pairs.length * 2 !== zPoles.length) throw new Error("expected complex-conjugate poles");
  const remaining = [...zeros];
  const built = [];
  const queue = [...pairs];
  while (queue.length) {
    queue.sort((a, b) => Math.abs(1 - abs(a)) - Math.abs(1 - abs(b)));
    const p = queue.shift();
    const picks = [];
    for (let k = 0; k < 2; k++) {
      let best = 0;
      for (let i = 1; i < remaining.length; i++) {
        if (abs(sub(p, c(remaining[i]))) < abs(sub(p, c(remaining[best])))) best = i;
      }
      picks.push(remaining.splice(best, 1)[0]);
    }
    const [z1, z2] = picks;
    built.push([1, -(z1 + z2), z1 * z2, 1, -2 * p.re, p.re * p.re + p.im * p.im]);
  }
  const sos = built.reverse();
  for (let i = 0; i < 3; i++) sos[0][i] *= gain;
  return sos;
}

function sosfilt(sos, x, zi) {
  const y = Float64Array.from(x);
  sos.forEach((s, k) => {
    const [b0, b1, b2, , a1, a2] = s;
    let [z1, z2] = zi[k];
    for (let n = 0; n < y.length; n++) {
      const xn = y[n];
      const yn = b0 * xn + z1;
      z1 = b1 * xn - a1 * yn + z2;
      z2 = b2 * xn - a2 * yn;
      y[n] = yn;
    }
  });
  return y;
}

function sosfiltZi(sos) {
  let scale = 1;
  return sos.map(([b0, b1, b2, , a1, a2]) => {
    const g = (b0 + b1 + b2) / (1 + a1 + a2);
    const z2 = b2 - a2 * g;
    const zi = [scale * (b1 - a1 * g + z2), scale * z2];
    scale *= g;
    return zi;
  });
}

/** Zero-phase filtering with odd extension at both ends (scipy.signal.sosfiltfilt). */
export function sosfiltfilt(sos, x) {
  const ntaps = 2 * sos.length + 1 - Math.min(
    sos.filter((s) => s[2] === 0).length, sos.filter((s) => s[5] === 0).length);
  const pad = 3 * ntaps;
  const n = x.length;
  if (n <= pad) throw new Error(`need more than ${pad} samples`);
  const ext = new Float64Array(n + 2 * pad);
  for (let i = 0; i < pad; i++) ext[i] = 2 * x[0] - x[pad - i];
  ext.set(x, pad);
  for (let i = 0; i < pad; i++) ext[pad + n + i] = 2 * x[n - 1] - x[n - 2 - i];
  const zi = sosfiltZi(sos);
  const scaled = (v) => zi.map(([a, b]) => [a * v, b * v]);
  const forward = sosfilt(sos, ext, scaled(ext[0]));
  const y0 = forward[forward.length - 1]; // read before reversing (reverse() is in place)
  const back = sosfilt(sos, forward.reverse(), scaled(y0));
  return back.reverse().slice(pad, pad + n);
}

/** Hann-windowed periodogram, zero-padded to at least minNfft points (scipy periodogram). */
export function periodogram(x, fs, minNfft = RATE.minNfft) {
  const n = x.length;
  let nfft = 1;
  while (nfft < Math.max(minNfft, n)) nfft <<= 1;
  const mean = x.reduce((a, v) => a + v, 0) / n;
  const re = new Float64Array(nfft);
  const im = new Float64Array(nfft);
  let wsum = 0;
  for (let i = 0; i < n; i++) {
    const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n); // periodic Hann
    re[i] = (x[i] - mean) * w;
    wsum += w * w;
  }
  fft(re, im);
  const half = nfft / 2;
  const freqs = new Float64Array(half + 1);
  const power = new Float64Array(half + 1);
  for (let k = 0; k <= half; k++) {
    freqs[k] = (k * fs) / nfft;
    const p = (re[k] * re[k] + im[k] * im[k]) / (fs * wsum);
    power[k] = k === 0 || k === half ? p : 2 * p;
  }
  return { freqs, power };
}

/** Highest peak inside [low, high], refined by parabolic interpolation. */
export function peakFrequency(freqs, power, low, high) {
  let k = -1;
  for (let i = 0; i < freqs.length; i++) {
    if (freqs[i] >= low && freqs[i] <= high && (k < 0 || power[i] > power[k])) k = i;
  }
  if (k < 0 || !(power[k] > 0)) return null;
  if (k > 0 && k < power.length - 1) {
    const [l, m, r] = [power[k - 1], power[k], power[k + 1]];
    const denom = l - 2 * m + r;
    const offset = denom !== 0 ? (0.5 * (l - r)) / denom : 0;
    return freqs[k] + offset * (freqs[1] - freqs[0]);
  }
  return freqs[k];
}

/** Power near f and 2f over the rest of the band, in dB (rate.spectral_snr_db). */
export function spectralSnrDb(freqs, power, refHz, band, halfWidth) {
  let signal = 0;
  let noise = 0;
  for (let i = 0; i < freqs.length; i++) {
    if (freqs[i] < band[0] || freqs[i] > band[1]) continue;
    const near = Math.abs(freqs[i] - refHz) <= halfWidth || Math.abs(freqs[i] - 2 * refHz) <= halfWidth;
    if (near) signal += power[i];
    else noise += power[i];
  }
  return signal > 0 && noise > 0 ? 10 * Math.log10(signal / noise) : null;
}

/** The band, with its upper edge lowered below the Nyquist frequency if needed. */
export function effectiveBand(band, fs, frac = RATE.maxNyquistFrac) {
  const high = Math.min(band[1], (frac * fs) / 2);
  return high > band[0] ? [band[0], high] : null;
}

/**
 * The protocol's estimator on one window (rate.analyze_window): detrend, zero-phase
 * Butterworth band-pass, Hann periodogram, highest in-band peak. Returns { hz, snrDb };
 * the SNR is measured around referenceHz (the demo, having no reference, passes the
 * estimate itself, which makes it a quality indicator).
 */
export function analyzeWindow(x, fs, band, referenceHz = null, opts = RATE) {
  const eff = effectiveBand(band, fs, opts.maxNyquistFrac);
  if (!eff || x.length < 3 * (2 * opts.order + 1) + 1) return { hz: null, snrDb: null };
  const scale = Math.max(1, ...Array.from(x, Math.abs));
  const detrended = linearDetrend(x);
  const ptp = Math.max(...detrended) - Math.min(...detrended);
  if (!(ptp > 1e-9 * scale)) return { hz: null, snrDb: null };
  const filtered = sosfiltfilt(butterBandpassSos(eff[0], eff[1], fs, opts.order), detrended);
  const { freqs, power } = periodogram(filtered, fs, opts.minNfft);
  const hz = peakFrequency(freqs, power, eff[0], eff[1]);
  const ref = referenceHz ?? hz;
  const snrDb = ref == null ? null
    : spectralSnrDb(freqs, power, ref, eff, (opts.snrHalfWidthBins * fs) / x.length);
  return { hz, snrDb };
}

// ---------------------------------------------------------------------------------------
// Signals (signals.py)

/** RGBA pixels -> luma (BT.601), as Float64Array. */
export function toGray(rgba, width, height) {
  const out = new Float64Array(width * height);
  for (let i = 0, j = 0; i < out.length; i++, j += 4) {
    out[i] = 0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2];
  }
  return out;
}

function gaussianKernel(sigma, order) {
  const radius = Math.floor(4 * sigma + 0.5);
  const k = [];
  let sum = 0;
  for (let x = -radius; x <= radius; x++) {
    const v = Math.exp((-0.5 * x * x) / (sigma * sigma));
    k.push(v);
    sum += v;
  }
  return k.map((v, i) => {
    const x = i - radius;
    return order === 0 ? v / sum : ((-x / (sigma * sigma)) * v) / sum;
  });
}

// Separable filtering with scipy.ndimage's "reflect" boundary (d c b a | a b c d | d c b a).
function separable(img, w, h, kRows, kCols) {
  const reflect = (i, n) => (i < 0 ? -i - 1 : i >= n ? 2 * n - i - 1 : i);
  const tmp = new Float64Array(w * h);
  const out = new Float64Array(w * h);
  const rr = (kRows.length - 1) / 2;
  const rc = (kCols.length - 1) / 2;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let j = -rr; j <= rr; j++) s += kRows[j + rr] * img[reflect(y - j, h) * w + x];
      tmp[y * w + x] = s;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let j = -rc; j <= rc; j++) s += kCols[j + rc] * tmp[y * w + reflect(x - j, w)];
      out[y * w + x] = s;
    }
  }
  return out;
}

/**
 * Least-squares (dy, dx) motion from `prev` to `cur` (signals.global_flow); positive dy is
 * down. Derivative-of-Gaussian gradients, borders of 3 pixels left out. 0 for crops
 * smaller than 8 pixels.
 */
export function globalFlow(prev, cur, w, h, sigma = 1) {
  if (Math.min(w, h) < 8) return { dy: 0, dx: 0 };
  const mean = Float64Array.from(prev, (v, i) => (v + cur[i]) / 2);
  const diff = Float64Array.from(cur, (v, i) => v - prev[i]);
  const g = gaussianKernel(sigma, 0);
  const d = gaussianKernel(sigma, 1);
  const gy = separable(mean, w, h, d, g);
  const gx = separable(mean, w, h, g, d);
  const gt = separable(diff, w, h, g, g);
  let syy = 0, syx = 0, sxx = 0, syt = 0, sxt = 0;
  for (let y = 3; y < h - 3; y++) {
    for (let x = 3; x < w - 3; x++) {
      const i = y * w + x;
      syy += gy[i] * gy[i];
      syx += gy[i] * gx[i];
      sxx += gx[i] * gx[i];
      syt += gy[i] * gt[i];
      sxt += gx[i] * gt[i];
    }
  }
  const det = syy * sxx - syx * syx;
  if (Math.abs(det) > 1e-12 * Math.max(1, syy * sxx)) {
    return { dy: (-syt * sxx + sxt * syx) / det, dx: (-sxt * syy + syt * syx) / det };
  }
  return { dy: syy > 0 ? -syt / syy : 0, dx: sxx > 0 ? -sxt / sxx : 0 };
}

const POS = [[0, 1, -1], [-2, 1, 1]];
const std = (v) => {
  const m = v.reduce((a, b) => a + b, 0) / v.length;
  return Math.sqrt(v.reduce((a, b) => a + (b - m) * (b - m), 0) / v.length);
};

/** POS on one window of mean RGB rows (signals.pos_projection). */
export function posProjection(rgb) {
  const n = rgb.length;
  const mean = [0, 1, 2].map((ch) => rgb.reduce((a, r) => a + r[ch], 0) / n);
  if (n < 2 || mean.some((m) => m <= 0)) return new Float64Array(n);
  const s = POS.map((p) => rgb.map((r) => p.reduce((a, w, ch) => a + (w * r[ch]) / mean[ch], 0)));
  const sd2 = std(s[1]);
  const h = s[0].map((v, i) => (sd2 > 0 ? v + (std(s[0]) / sd2) * s[1][i] : v));
  const hm = h.reduce((a, b) => a + b, 0) / n;
  return Float64Array.from(h, (v) => v - hm);
}

/** POS pulse signal with overlap-added sliding windows of windowS seconds (signals.pos). */
export function pos(rgb, fs, windowS) {
  const n = rgb.length;
  const len = Math.max(2, Math.ceil(windowS * fs));
  if (len >= n) return posProjection(rgb);
  const out = new Float64Array(n);
  for (let start = 0; start + len <= n; start++) {
    const part = posProjection(rgb.slice(start, start + len));
    for (let i = 0; i < len; i++) out[start + i] += part[i];
  }
  return out;
}

/** Samples at times t (seconds) resampled to a uniform grid at fs, by linear interpolation. */
export function resampleUniform(t, v, fs) {
  const n = Math.floor((t[t.length - 1] - t[0]) * fs) + 1;
  const out = new Float64Array(Math.max(0, n));
  let j = 0;
  for (let i = 0; i < n; i++) {
    const ti = t[0] + i / fs;
    while (j < t.length - 2 && t[j + 1] < ti) j++;
    const span = t[j + 1] - t[j];
    const a = span > 0 ? (ti - t[j]) / span : 0;
    out[i] = v[j] + Math.min(1, Math.max(0, a)) * (v[j + 1] - v[j]);
  }
  return out;
}

// ---------------------------------------------------------------------------------------
// Regions (roi.py). Landmarks: arrays of 33 [x, y, visibility], x and y normalized.

const NOSE = 0, LEFT_SHOULDER = 11, RIGHT_SHOULDER = 12;
const FACE = [...Array(11).keys()];
const EYES = [1, 2, 3, 4, 5, 6], MOUTH = [9, 10];

function visible(lm, i, threshold) {
  const [x, y, v] = lm[i];
  return v >= threshold && x >= 0 && x <= 1 && y >= 0 && y <= 1;
}

function median(values) {
  const s = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!s.length) return NaN;
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function clipBox(r0, r1, c0, c1, h, w) {
  const box = [
    Math.min(Math.max(Math.floor(r0), 0), h), Math.min(Math.max(Math.ceil(r1), 0), h),
    Math.min(Math.max(Math.floor(c0), 0), w), Math.min(Math.max(Math.ceil(c1), 0), w),
  ];
  return box[1] - box[0] < 12 || box[3] - box[2] < 12 ? null : box;
}

/** Shoulder band (M1): across the shoulder line, 0.4 shoulder widths high (roi._shoulder_band). */
export function shoulderBand(med, w, h) {
  const lx = med[LEFT_SHOULDER][0] * w, ly = med[LEFT_SHOULDER][1] * h;
  const rx = med[RIGHT_SHOULDER][0] * w, ry = med[RIGHT_SHOULDER][1] * h;
  const [left, right] = [Math.min(lx, rx), Math.max(lx, rx)];
  const sy = (ly + ry) / 2;
  const sw = Math.max(Math.abs(lx - rx), 1);
  return clipBox(sy - 0.2 * sw, sy + 0.2 * sw, left - 0.15 * sw, right + 0.15 * sw, h, w);
}

/** Face skin box (M2, M3): between the outer eye corners, below the eyes to the mouth. */
export function faceBox(med, w, h) {
  const xs = [med[3][0] * w, med[6][0] * w];
  const eyeY = (EYES.reduce((a, i) => a + med[i][1], 0) / EYES.length) * h;
  const mouthY = (MOUTH.reduce((a, i) => a + med[i][1], 0) / MOUTH.length) * h;
  if (![...xs, eyeY, mouthY].every(Number.isFinite)) return null;
  const d = Math.abs(xs[0] - xs[1]);
  const box = [
    Math.min(Math.max(Math.floor(eyeY + 0.1 * d), 0), h), Math.min(Math.max(Math.ceil(mouthY), 0), h),
    Math.min(Math.max(Math.floor(Math.min(...xs)), 0), w), Math.min(Math.max(Math.ceil(Math.max(...xs)), 0), w),
  ];
  return box[1] - box[0] >= 2 && box[3] - box[2] >= 2 ? box : null;
}

/** Band below the face, used when the shoulders are not visible (roi.face_anchored_band). */
export function faceAnchoredBand(med, w, h) {
  const xs = FACE.map((i) => med[i][0] * w).filter(Number.isFinite);
  const mouthY = (MOUTH.reduce((a, i) => a + med[i][1], 0) / MOUTH.length) * h;
  if (!xs.length || !Number.isFinite(mouthY)) return null;
  const [fx0, fx1] = [Math.min(...xs), Math.max(...xs)];
  const fw = fx1 - fx0;
  const cx = (fx0 + fx1) / 2;
  return clipBox(mouthY + 0.5 * fw, h, cx - 1.5 * fw, cx + 1.5 * fw, h, w);
}

/**
 * Shoulder band and face box from landmarks sampled over time (roi.measurement_regions):
 * medians over the frames where the landmarks are visible.
 */
export function measurementRegions(samples, w, h, threshold = 0.5, minShoulderFrac = 0.5) {
  const n = samples.length;
  const both = samples.filter((lm) => visible(lm, LEFT_SHOULDER, threshold) && visible(lm, RIGHT_SHOULDER, threshold));
  const faces = samples.filter((lm) => visible(lm, NOSE, threshold));
  const nan = [NaN, NaN, NaN];
  const medFace = Array.from({ length: 33 }, () => nan);
  if (faces.length) {
    for (const i of FACE) medFace[i] = [0, 1, 2].map((k) => median(faces.map((lm) => lm[i][k])));
  }
  const face = faces.length ? faceBox(medFace, w, h) : null;
  let shoulder = null;
  let source = "none";
  if (n && both.length / n >= minShoulderFrac) {
    const med = Array.from({ length: 33 }, () => nan);
    for (const i of [LEFT_SHOULDER, RIGHT_SHOULDER]) {
      med[i] = [0, 1, 2].map((k) => median(both.map((lm) => lm[i][k])));
    }
    shoulder = shoulderBand(med, w, h);
    source = "pose";
  } else if (faces.length) {
    shoulder = faceAnchoredBand(medFace, w, h);
    source = "face_anchored";
  }
  return { shoulder, face, shoulderSource: source };
}
