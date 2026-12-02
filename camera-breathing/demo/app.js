// Live demo: breathing (M1, shoulder motion) and heart rate (M3, face color with POS) from
// the webcam, on the camera image and on a copy compressed in real time with WebCodecs.
// Everything runs in this tab; no frame leaves the device. The measurement itself is in
// dsp.js (the project's protocol); this file only handles the camera, the codec and the page.

import * as dsp from "./dsp.js";

const W = 320; // processing size, the size of the SCAMPS videos
const H = 240;
// MediaPipe comes from this site (scripts/fetch_demo_assets.sh adds it at deploy time) and,
// where it is missing (a local copy of the demo), from the public CDNs. The model is the one
// the experiments used (src/breathing/roi.py).
const LOCAL = new URL("mediapipe/", import.meta.url).href;
const CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const SOURCES = [
  {
    name: "this site",
    bundle: `${LOCAL}vision_bundle.mjs`,
    wasm: `${LOCAL}wasm`,
    model: `${LOCAL}pose_landmarker_full.task`,
  },
  {
    name: "cdn.jsdelivr.net and storage.googleapis.com",
    bundle: `${CDN}/vision_bundle.mjs`,
    wasm: `${CDN}/wasm`,
    model:
      "https://storage.googleapis.com/mediapipe-models/pose_landmarker/" +
      "pose_landmarker_full/float16/1/pose_landmarker_full.task",
  },
];
const STALL_S = 30; // a download that receives nothing for this long has failed
const ENGINE_TIMEOUT_S = 120; // starting MediaPipe (it downloads its WebAssembly engine)
const REGIONS = { sampleFps: 2, threshold: 0.5, minShoulderFrac: 0.5 }; // configs/protocol.yaml
const LOCATE_S = 4; // seconds of pose samples before the regions are fixed
const HISTORY_S = 40; // a little more than the longest window
const MAX_GAP_S = 1; // a longer pause (hidden tab, stalled camera) restarts the measurement
const KEYFRAME_EVERY = 250; // frames between keyframes, the x264 default
const UPDATE_MS = 500;
const CODECS = [
  { name: "H.264", codec: "avc1.42001f", extra: { avc: { format: "annexb" } } },
  { name: "VP8", codec: "vp8", extra: {} },
];

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);

// ---------------------------------------------------------------------------------------
// Per-frame signals of one video (the camera image or its compressed copy)

function grayCrop(rgba, [r0, r1, c0, c1]) {
  const w = c1 - c0;
  const out = new Float64Array(w * (r1 - r0));
  for (let r = r0, k = 0; r < r1; r++) {
    for (let j = (r * W + c0) * 4, end = j + w * 4; j < end; j += 4, k++) {
      out[k] = 0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2];
    }
  }
  return out;
}

function meanRgb(rgba, [r0, r1, c0, c1]) {
  const sum = [0, 0, 0];
  for (let r = r0; r < r1; r++) {
    for (let j = (r * W + c0) * 4, end = (r * W + c1) * 4; j < end; j += 4) {
      sum[0] += rgba[j];
      sum[1] += rgba[j + 1];
      sum[2] += rgba[j + 2];
    }
  }
  const n = (r1 - r0) * (c1 - c0);
  return sum.map((s) => s / n);
}

class Track {
  constructor() {
    this.reset();
  }

  reset() {
    this.t = [];
    this.motion = []; // cumulative vertical displacement of the shoulder band, px (+ = down)
    this.rgb = []; // mean RGB of the face box
    this.prev = null;
    this.cum = 0;
  }

  push(t, rgba, regions) {
    if (this.t.length && t - this.t[this.t.length - 1] > MAX_GAP_S) this.reset();
    if (this.t.length && t <= this.t[this.t.length - 1]) return;
    if (regions.shoulder) {
      const [r0, r1, c0, c1] = regions.shoulder;
      const crop = grayCrop(rgba, regions.shoulder);
      if (this.prev) this.cum += dsp.globalFlow(this.prev, crop, c1 - c0, r1 - r0).dy;
      this.prev = crop;
    }
    this.t.push(t);
    this.motion.push(this.cum);
    this.rgb.push(regions.face ? meanRgb(rgba, regions.face) : [0, 0, 0]);
    const drop = this.t.findIndex((v) => v >= t - HISTORY_S);
    if (drop > 0) {
      this.t.splice(0, drop);
      this.motion.splice(0, drop);
      this.rgb.splice(0, drop);
    }
  }

  span() {
    return this.t.length > 1 ? this.t[this.t.length - 1] - this.t[0] : 0;
  }

  fps() {
    return this.t.length > 1 ? (this.t.length - 1) / this.span() : 0;
  }
}

// ---------------------------------------------------------------------------------------
// Rates over the latest window, as in the experiments

function bandpassed(x, fs, band) {
  const eff = dsp.effectiveBand(band, fs);
  if (!eff || x.length < 16) return null;
  return dsp.sosfiltfilt(dsp.butterBandpassSos(eff[0], eff[1], fs), dsp.linearDetrend(x));
}

function lastWindow(track, seconds) {
  const end = track.t[track.t.length - 1];
  const i0 = track.t.findIndex((v) => v >= end - seconds - 1e-9);
  return Math.max(0, i0);
}

/** Breathing and heart rate of a track; null for a measurement that has no data yet. */
function estimate(track, regions) {
  const out = { breathing: null, heart: null };
  const fs = track.fps();
  if (fs < 5) return out;
  const t = track.t;
  if (regions.shoulder && track.span() >= dsp.BREATHING.windowS - 0.5 / fs) {
    const i0 = lastWindow(track, dsp.BREATHING.windowS);
    const x = dsp.resampleUniform(t.slice(i0), track.motion.slice(i0), fs);
    out.breathing = {
      ...dsp.analyzeWindow(x, fs, dsp.BREATHING.band),
      wave: bandpassed(x, fs, dsp.BREATHING.band),
      t0: t[i0],
      fs,
    };
  }
  if (regions.face && track.span() >= dsp.HEART.windowS - 0.5 / fs) {
    // POS overlap-added over the whole history, then cut to the window (pipeline.py).
    const rgb = [0, 1, 2].map((ch) => dsp.resampleUniform(t, track.rgb.map((v) => v[ch]), fs));
    const pulse = dsp.pos(Array.from(rgb[0], (_, i) => [rgb[0][i], rgb[1][i], rgb[2][i]]), fs, dsp.HEART.posWindowS);
    const n = Math.floor(dsp.HEART.windowS * fs) + 1;
    const x = pulse.slice(Math.max(0, pulse.length - n));
    out.heart = {
      ...dsp.analyzeWindow(x, fs, dsp.HEART.band),
      wave: bandpassed(x, fs, dsp.HEART.band),
      t0: t[0] + (pulse.length - x.length) / fs,
      fs,
    };
  }
  return out;
}

// ---------------------------------------------------------------------------------------
// Real-time compression: encode the processed frames and decode them again (WebCodecs)

async function pickCodec(kbps) {
  for (const c of CODECS) {
    for (const bitrateMode of ["constant", "variable"]) {
      const encoder = {
        codec: c.codec,
        width: W,
        height: H,
        bitrate: kbps * 1000,
        bitrateMode,
        framerate: 30,
        latencyMode: "realtime",
        ...c.extra,
      };
      const decoder = { codec: c.codec, codedWidth: W, codedHeight: H };
      try {
        const [e, d] = await Promise.all([
          VideoEncoder.isConfigSupported(encoder),
          VideoDecoder.isConfigSupported(decoder),
        ]);
        if (e.supported && d.supported) return { name: c.name, bitrateMode, encoder, decoder };
      } catch {
        // not supported in this browser; try the next one
      }
    }
  }
  return null;
}

class Compressor {
  constructor(onFrame) {
    this.onFrame = onFrame;
    this.encoder = null;
    this.decoder = null;
    this.info = null;
    this.error = null;
  }

  static available() {
    return "VideoEncoder" in window && "VideoDecoder" in window && "VideoFrame" in window;
  }

  async start(kbps) {
    this.stop();
    this.error = null;
    if (!kbps) return;
    if (!Compressor.available()) {
      this.error = "This browser has no WebCodecs; try a recent Chrome, Edge or Safari.";
      return;
    }
    const choice = await pickCodec(kbps);
    if (!choice) {
      this.error = "No video encoder in this browser supports this setting.";
      return;
    }
    this.info = { ...choice, kbps };
    this.frames = 0;
    this.chunks = []; // [time, bytes] of the encoded frames
    this.decoder = new VideoDecoder({ output: (frame) => this.onFrame(frame), error: (e) => this.fail(e) });
    this.decoder.configure(choice.decoder);
    this.encoder = new VideoEncoder({
      output: (chunk) => {
        this.chunks.push([performance.now() / 1000, chunk.byteLength]);
        if (this.decoder?.state === "configured") this.decoder.decode(chunk);
      },
      error: (e) => this.fail(e),
    });
    this.encoder.configure(choice.encoder);
  }

  encode(canvas, t) {
    if (this.encoder?.state !== "configured" || this.encoder.encodeQueueSize > 2) return;
    const frame = new VideoFrame(canvas, { timestamp: Math.round(t * 1e6) });
    this.encoder.encode(frame, { keyFrame: this.frames % KEYFRAME_EVERY === 0 });
    this.frames++;
    frame.close();
  }

  /** Bitrate actually produced over the last 5 s, in kbps. */
  measuredKbps() {
    const now = performance.now() / 1000;
    this.chunks = (this.chunks ?? []).filter(([t]) => t > now - 5);
    if (this.chunks.length < 2) return null;
    const seconds = Math.max(1, now - this.chunks[0][0]);
    return (8 * this.chunks.reduce((a, [, b]) => a + b, 0)) / seconds / 1000;
  }

  fail(e) {
    this.error = `The video codec stopped: ${e.message}`;
    this.stop();
  }

  stop() {
    for (const codec of [this.encoder, this.decoder]) {
      if (codec && codec.state !== "closed") codec.close();
    }
    this.encoder = this.decoder = this.info = null;
  }
}

// ---------------------------------------------------------------------------------------
// Regions: from MediaPipe pose over the first seconds, or given in the URL

function boxParam(name) {
  const v = params.get(name);
  if (!v) return null;
  const box = v.split(",").map(Number);
  const ok = box.length === 4 && box.every(Number.isInteger) && box[0] < box[1] && box[2] < box[3];
  return ok ? box : null;
}

let landmarker = null;
let loading = null; // the download in progress, shared by retries
let source = SOURCES[0];

/** This site when it has the MediaPipe files, otherwise the CDNs. */
async function pickSource() {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 5000);
  try {
    const response = await fetch(SOURCES[0].model, { method: "HEAD", signal: controller.signal });
    return response.ok ? SOURCES[0] : SOURCES[1];
  } catch {
    return SOURCES[1];
  } finally {
    clearTimeout(timer);
  }
}

/** Fetch a file with progress; fails when no data arrives for STALL_S seconds. */
async function download(url, onProgress) {
  const controller = new AbortController();
  let timer;
  const arm = () => {
    clearTimeout(timer);
    timer = setTimeout(() => controller.abort(), STALL_S * 1000);
  };
  arm();
  try {
    const response = await fetch(url, { signal: controller.signal });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const total = Number(response.headers.get("content-length")) || 0;
    const reader = response.body.getReader();
    const parts = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      arm();
      parts.push(value);
      received += value.length;
      onProgress(received, total);
    }
    const out = new Uint8Array(received);
    let offset = 0;
    for (const part of parts) {
      out.set(part, offset);
      offset += part.length;
    }
    return out;
  } catch (e) {
    throw controller.signal.aborted ? new Error(`no data for ${STALL_S} s`) : e;
  } finally {
    clearTimeout(timer);
  }
}

function poseLandmarker() {
  loading ??= (async () => {
    source = await pickSource();
    const mb = (n) => (n / 1e6).toFixed(1);
    const model = await download(source.model, (got, total) =>
      setStatus(
        `Downloading the pose model from ${source.name}: ${mb(got)}${total ? ` / ${mb(total)}` : ""} MB ` +
          "(first visit only)…",
      ),
    );
    setStatus(`Starting the pose model (its engine also comes from ${source.name})…`);
    const { FilesetResolver, PoseLandmarker } = await withTimeout(import(source.bundle), ENGINE_TIMEOUT_S);
    const files = await FilesetResolver.forVisionTasks(source.wasm);
    landmarker = await withTimeout(
      PoseLandmarker.createFromOptions(files, {
        baseOptions: { modelAssetBuffer: model, delegate: "CPU" },
        runningMode: "IMAGE",
        numPoses: 1,
      }),
      ENGINE_TIMEOUT_S,
    );
    return landmarker;
  })().catch((e) => {
    loading = null; // let "Find regions again" start a new download
    throw e;
  });
  return loading;
}

function withTimeout(promise, seconds) {
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`no answer after ${seconds} s`)), seconds * 1000);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

function landmarks(canvas) {
  const result = landmarker.detect(canvas);
  const pose = result.landmarks?.[0];
  if (!pose) return Array.from({ length: 33 }, () => [NaN, NaN, NaN]);
  return pose.slice(0, 33).map((p) => [p.x, p.y, p.visibility ?? NaN]);
}

// ---------------------------------------------------------------------------------------
// Drawing

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function drawBoxes(ctx, regions) {
  ctx.lineWidth = 2;
  for (const [key, color] of [["shoulder", "--shoulder"], ["face", "--face"]]) {
    const box = regions[key];
    if (!box) continue;
    ctx.strokeStyle = css(color);
    ctx.strokeRect(box[2] + 1, box[0] + 1, box[3] - box[2] - 2, box[1] - box[0] - 2);
  }
}

function setupChart(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const { width, height } = canvas.getBoundingClientRect();
  if (canvas.width !== Math.round(width * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height };
}

/** Band-passed waveforms of the latest window, each scaled to its own peak. */
function drawChart(canvas, series, seconds, end) {
  const { ctx, width, height } = setupChart(canvas);
  const pad = { l: 8, r: 8, t: 8, b: 20 };
  const x = (t) => pad.l + ((t - (end - seconds)) / seconds) * (width - pad.l - pad.r);
  const mid = pad.t + (height - pad.t - pad.b) / 2;
  const half = (height - pad.t - pad.b) / 2 - 2;
  ctx.strokeStyle = css("--grid");
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, mid);
  ctx.lineTo(width - pad.r, mid);
  ctx.stroke();
  ctx.fillStyle = css("--muted");
  ctx.font = "11px system-ui, sans-serif";
  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  ctx.fillText(`−${seconds} s`, pad.l, height - 2);
  ctx.textAlign = "right";
  ctx.fillText("now", width - pad.r, height - 2);
  for (const { est, color } of series) {
    if (!est?.wave) continue;
    const peak = Math.max(1e-12, ...Array.from(est.wave, Math.abs));
    ctx.strokeStyle = css(color);
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.beginPath();
    est.wave.forEach((v, i) => {
      const px = x(est.t0 + i / est.fs);
      const py = mid - (v / peak) * half;
      if (i) ctx.lineTo(px, py);
      else ctx.moveTo(px, py);
    });
    ctx.stroke();
  }
}

// ---------------------------------------------------------------------------------------
// The page

const work = document.createElement("canvas");
work.width = W;
work.height = H;
const workCtx = work.getContext("2d", { willReadFrequently: true });
const decoded = document.createElement("canvas");
decoded.width = W;
decoded.height = H;
const decodedCtx = decoded.getContext("2d", { willReadFrequently: true });
const viewRaw = $("view-raw").getContext("2d");
const viewComp = $("view-comp").getContext("2d");

const state = {
  phase: "idle", // idle → locating → measuring
  regions: { shoulder: null, face: null, shoulderSource: "none" },
  fixedRegions: Boolean(boxParam("shoulder") || boxParam("face")),
  samples: [],
  locateStart: 0,
  lastSample: -Infinity,
  raw: new Track(),
  comp: new Track(),
  video: null,
};

// The compressed copy is shown from the start; it is measured once the regions are known.
const compressor = new Compressor((frame) => {
  decodedCtx.drawImage(frame, 0, 0, W, H);
  const t = frame.timestamp / 1e6;
  frame.close();
  const measuring = state.phase === "measuring";
  if (measuring) state.comp.push(t, decodedCtx.getImageData(0, 0, W, H).data, state.regions);
  viewComp.drawImage(decoded, 0, 0);
  if (measuring) drawBoxes(viewComp, state.regions);
});

function setStatus(text, kind = "info") {
  $("status").textContent = text;
  $("status").dataset.kind = kind;
}

function startMeasuring() {
  state.raw.reset();
  state.comp.reset();
  state.phase = "measuring";
  const { shoulder, face } = state.regions;
  const missing = [!shoulder && "shoulder band (breathing)", !face && "face box (heart rate)"].filter(Boolean);
  const again = "Move into view and press “Find regions again”.";
  setStatus(
    missing.length === 2
      ? `No face or shoulders found. ${again}`
      : missing.length
        ? `Measuring, but not found: ${missing[0]}. ${again}`
        : "Measuring. Sit still and breathe normally; the first breathing rate appears after 30 s.",
  );
}

async function locate() {
  state.raw.reset();
  state.comp.reset();
  if (state.fixedRegions) {
    state.regions = { shoulder: boxParam("shoulder"), face: boxParam("face"), shoulderSource: "url" };
    startMeasuring();
    return;
  }
  state.phase = "idle";
  setStatus("Preparing the pose model…");
  try {
    await poseLandmarker();
  } catch (e) {
    setStatus(
      `Could not load the pose model from ${source.name} (${e.message}). ` +
        "Check the connection, then press “Find regions again”.",
      "error",
    );
    return;
  }
  state.samples = [];
  state.locateStart = performance.now() / 1000;
  state.lastSample = -Infinity;
  state.phase = "locating";
}

function samplePose(t) {
  if (t - state.lastSample < 1 / REGIONS.sampleFps) return;
  state.lastSample = t;
  try {
    state.samples.push(landmarks(work));
  } catch (e) {
    state.phase = "idle";
    setStatus(`Pose detection failed (${e.message}). Press “Find regions again” to retry.`, "error");
    return;
  }
  const left = Math.ceil(LOCATE_S - (t - state.locateStart));
  setStatus(`Finding face and shoulders… ${Math.max(0, left)} s (keep both shoulders in view)`);
  if (t - state.locateStart >= LOCATE_S) {
    state.regions = dsp.measurementRegions(state.samples, W, H, REGIONS.threshold, REGIONS.minShoulderFrac);
    startMeasuring();
  }
}

function onFrame() {
  const video = state.video;
  const t = performance.now() / 1000;
  // Centre crop to 4:3, scaled to the processing size.
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  try {
    if (vw && vh) {
      const scale = Math.min(vw / W, vh / H);
      const sw = W * scale;
      const sh = H * scale;
      workCtx.drawImage(video, (vw - sw) / 2, (vh - sh) / 2, sw, sh, 0, 0, W, H);
      if (state.phase === "locating") samplePose(t);
      if (state.phase === "measuring") state.raw.push(t, workCtx.getImageData(0, 0, W, H).data, state.regions);
      compressor.encode(work, t);
      viewRaw.drawImage(work, 0, 0);
      if (state.phase === "measuring") drawBoxes(viewRaw, state.regions);
    }
  } catch (e) {
    setStatus(`Error while processing the video: ${e.message}`, "error");
  } finally {
    nextFrame(); // keep the loop alive whatever happened in this frame
  }
}

function nextFrame() {
  const video = state.video;
  if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) video.requestVideoFrameCallback(onFrame);
  else requestAnimationFrame(onFrame);
}

function formatRate(est, digits) {
  return est?.hz == null ? "–" : (est.hz * 60).toFixed(digits);
}

function showReadout(id, est, track, seconds, digits, active) {
  const value = $(id);
  const sub = $(`${id}-q`);
  value.dataset.value = est?.hz == null ? "" : String(est.hz * 60);
  value.dataset.snr = est?.snrDb == null ? "" : String(est.snrDb);
  value.textContent = active ? formatRate(est, digits) : "–";
  if (!active) sub.textContent = "";
  else if (!est) sub.textContent = `collecting ${Math.min(seconds, Math.floor(track.span()))} / ${seconds} s`;
  else sub.textContent = est.snrDb == null ? "no peak" : `peak quality ${est.snrDb.toFixed(1)} dB`;
}

function showDifference(id, a, b, digits) {
  const el = $(id);
  const ok = a?.hz != null && b?.hz != null;
  const d = ok ? (b.hz - a.hz) * 60 : null;
  const shown = ok ? Math.abs(d).toFixed(digits) : "";
  const sign = !ok || Number(shown) === 0 ? "" : d > 0 ? "+" : "−";
  el.dataset.value = ok ? String(d) : "";
  el.textContent = ok ? `${sign}${shown}` : "–";
}

function update() {
  if (state.phase === "measuring") {
    const { regions } = state;
    const compOn = Boolean(compressor.info);
    const raw = estimate(state.raw, regions);
    const comp = compOn ? estimate(state.comp, regions) : { breathing: null, heart: null };
    const b = dsp.BREATHING.windowS;
    const h = dsp.HEART.windowS;
    showReadout("breath-raw", raw.breathing, state.raw, b, 1, Boolean(regions.shoulder));
    showReadout("breath-comp", comp.breathing, state.comp, b, 1, compOn && Boolean(regions.shoulder));
    showReadout("heart-raw", raw.heart, state.raw, h, 0, Boolean(regions.face));
    showReadout("heart-comp", comp.heart, state.comp, h, 0, compOn && Boolean(regions.face));
    showDifference("breath-diff", raw.breathing, comp.breathing, 1);
    showDifference("heart-diff", raw.heart, comp.heart, 0);
    const end = state.raw.t[state.raw.t.length - 1] ?? 0;
    drawChart($("chart-breath"), [{ est: raw.breathing, color: "--raw" }, { est: comp.breathing, color: "--comp" }], b, end);
    drawChart($("chart-heart"), [{ est: raw.heart, color: "--raw" }, { est: comp.heart, color: "--comp" }], h, end);
    $("fps").textContent = state.raw.t.length > 1 ? `${state.raw.fps().toFixed(0)} frames/s` : "";
  }
  const info = compressor.info;
  const kbps = info ? compressor.measuredKbps() : null;
  $("comp-caption").textContent = compressor.error
    ? compressor.error
    : info
      ? `${info.name}, target ${info.kbps} kbps${kbps == null ? "" : `, actual ${kbps.toFixed(0)} kbps`}`
      : "Compression off";
  $("comp-caption").dataset.codec = info?.name ?? "";
  $("comp-caption").dataset.kbps = kbps == null ? "" : String(kbps);
}

async function setBitrate() {
  const kbps = Number($("bitrate").value);
  state.comp.reset();
  if (!kbps) viewComp.clearRect(0, 0, W, H);
  await compressor.start(kbps);
}

async function start() {
  $("start").disabled = true;
  setStatus("Asking for the camera…");
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
      audio: false,
    });
  } catch (e) {
    setStatus(`No camera: ${e.message}`);
    $("start").disabled = false;
    return;
  }
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.srcObject = stream;
  await video.play();
  state.video = video;
  $("start").hidden = true;
  $("relocate").disabled = state.fixedRegions;
  await setBitrate();
  nextFrame();
  setInterval(update, UPDATE_MS);
  await locate();
}

const preset = params.get("bitrate");
if (preset && [...$("bitrate").options].some((o) => o.value === preset)) $("bitrate").value = preset;
$("start").addEventListener("click", start);
$("relocate").addEventListener("click", locate);
$("bitrate").addEventListener("change", setBitrate);
if (!Compressor.available()) {
  $("comp-caption").textContent = "This browser has no WebCodecs: only the camera image is measured.";
}
