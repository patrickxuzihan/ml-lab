# Does camera-based breathing measurement survive video compression?

**Breathing measured from shoulder motion survives video compression far better than anything measured from skin color: on 100 synthetic SCAMPS videos it kept a 100% success rate down to H.264 at CRF 38 (median 9 kbps), while breathing and heart rate from face color lost 17 and 27 percentage points already at the first lossy rung (CRF 18, 144 kbps).** When only the face is in view, head motion does as well on synthetic video, and a deep model trained on compressed videos catches up with it but does not beat it.

Video from phones, video calls and cloud storage is almost always compressed before an algorithm sees it. I measured breathing rate from shoulder motion, breathing rate from face color and heart rate from face color on the same clips, compressed the clips the way storage and video calls do, and asked:

1. How does compression (H.264 and H.265 at different bitrates) change the error of camera-based breathing measurement, and where does it break down?
2. Is breathing more robust to compression than heart rate, and is that because of the signal type (motion or color) or the frequency (slow or fast)?
3. At a fixed bitrate, how should frame rate and resolution be traded off for each measurement?
4. Can one targeted fix, training a model with compressed videos, recover accuracy at low bitrates?

**Live demo:** [patrickxuzihan.github.io/ml-lab](https://patrickxuzihan.github.io/ml-lab/) measures breathing and heart rate from your webcam, before and after real-time compression, entirely in the browser ([details](#live-demo)).

Every number on this page comes from a file under [`results/`](results/); the headline numbers are collected, with their confidence intervals, in [`results/20261202_summary/tables.md`](results/20261202_summary/tables.md). Brackets are 95% confidence intervals from a bootstrap over subjects; `*` marks a paired difference whose interval excludes zero. A window is a success when the estimate is within ±2 breaths/min (breathing) or ±5 beats/min (heart rate) of the reference.

## Results

![Success rate of the three measurements across the four compression ladders on SCAMPS](results/20261202_summary/figures/compression_scamps.png)

**Breakdown points**: the highest-quality rung from which the success rate drops by more than 10 points against the uncompressed video and stays down (median measured bitrate in brackets).

| Data | Ladder | M1 breathing, shoulder motion | M2 breathing, face color | M3 heart rate, face color |
|---|---|---|---|---|
| SCAMPS | H.264 quality (CRF) | CRF 43 (8 kbps) | CRF 18 (144 kbps) | CRF 18 (144 kbps) |
| SCAMPS | H.265 quality (CRF) | CRF 43 (11 kbps) | CRF 18 (136 kbps) | CRF 18 (136 kbps) |
| SCAMPS | H.264 video call | none down to 125 kbps | 250 kbps | 1000 kbps |
| SCAMPS | H.265 video call | none down to 125 kbps | 1000 kbps | 1000 kbps |
| UBFC-rPPG | H.264 quality (CRF) | see agreement below | see agreement below | CRF 18 (513 kbps) |
| UBFC-rPPG | H.265 quality (CRF) | see agreement below | see agreement below | CRF 18 (215 kbps) |
| UBFC-rPPG | H.264 video call | see agreement below | see agreement below | 2000 kbps |
| UBFC-rPPG | H.265 video call | see agreement below | see agreement below | 1000 kbps |

On the real UBFC-rPPG videos there is no reliable breathing reference (see Limitations), so breathing is judged by **agreement**: the share of windows whose estimate on the compressed video stays within the tolerance of the estimate on the uncompressed video. It measures stability, not accuracy.

| UBFC-rPPG (42 subjects) | M1 agreement (%) | M2 agreement (%) | M3 agreement (%) | M3 success vs contact PPG (%) |
|---|---|---|---|---|
| H.264 CRF 18 | 100.0 [100.0, 100.0] | 85.2 [76.5, 92.6] | 68.1 [58.7, 76.6] | 64.5 [54.8, 73.8] |
| H.264 CRF 43 | 86.4 [77.4, 93.9] | 49.4 [38.3, 59.8] | 9.7 [5.7, 14.1] | 8.1 [4.5, 12.0] |
| H.264 125 kbps | 98.8 [96.2, 100.0] | 65.4 [54.3, 76.2] | 26.2 [19.6, 33.2] | 23.8 [17.7, 30.9] |
| H.265 125 kbps | 100.0 [100.0, 100.0] | 71.6 [60.7, 81.7] | 62.9 [54.9, 70.8] | 60.9 [52.8, 69.1] |

![Heart-rate success at 125 kbps by frame rate and resolution on UBFC-rPPG](results/20261202_summary/figures/allocation_ubfc_heart.png)

**Face-only video** (phase 5): the same SCAMPS test videos cut to a square around the head, with no shoulders in view. M4 measures breathing from the vertical motion of the head; A and B are the same deep model trained without and with compressed versions of the training videos, for 60 epochs, five seeds each.

![Success rate on face-only SCAMPS video, models trained for 60 epochs](results/20261201_phase5_analysis/figures/scamps_success_60_epochs.png)

| Face-only SCAMPS (99 videos), success (%) | M4 head motion | A, no augmentation | B, compression augmentation | B − M4 (pp) | B − A (pp) |
|---|---|---|---|---|---|
| H.264 CRF 43 | 96.0 [91.9, 99.0] | 43.0 [35.4, 64.6] | 94.5 [93.9, 94.9] | −1.4, no seed significant | +51.5, all 5 seeds significant |
| H.265 CRF 38 | 92.9 [87.9, 98.0] | 42.4 [33.3, 56.6] | 92.1 [90.9, 93.9] | −0.8, no seed significant | +49.7, all 5 seeds significant |
| H.265 CRF 43 | 47.5 [37.4, 57.6] | 9.9 [8.1, 13.1] | 47.3 [43.4, 52.5] | −0.2, no seed significant | +37.4, all 5 seeds significant |

For A and B the brackets are the lowest and highest of the five seeds, and the differences are paired per seed. Full tables: [`results/20261201_phase5_analysis/tables.md`](results/20261201_phase5_analysis/tables.md).

## Method

- **Data.**
  - [SCAMPS](notes/00-datasets.md): synthetic faces with exact breathing and pulse waveforms. The compression experiments use the first 100 videos, all with a still head. The deep model trains on 2600 others, most with head movement.
  - [UBFC-rPPG](notes/00-datasets.md): 42 real people, uncompressed 640×480 video, with a contact pulse oximeter. Its breathing reference is derived from the pulse waveform and is usable in only 12 of 81 windows (14.8% [6.2, 23.5]).
- **Measurements** ([protocol](configs/protocol.yaml), reasons in [notes/02-protocol.md](notes/02-protocol.md)).
  - Regions are found once on the uncompressed video with MediaPipe pose and reused for every compressed version.
  - M1 is the vertical optical flow of a band across the shoulders; M2 and M3 are the face color through POS (one projection per window for breathing, 1.6-second windows for heart rate). M4 is the vertical motion of the head, for face-only video.
  - Every signal, and every reference waveform, goes through the same estimator: detrend, band-pass (0.1–0.7 Hz breathing, 0.7–3 Hz heart rate), Hann-windowed periodogram, highest peak with parabolic interpolation, in 30-second (breathing) or 10-second (heart rate) windows.
- **Compression** (ffmpeg, libx264 and libx265, a single keyframe, single-threaded encoders so that every run gives the same bitstream).
  - Storage: CRF 0–43.
  - Video call: 2000–125 kbps with zero-latency tuning and no B-frames.
  - Bitrate allocation: 500–125 kbps after keeping every 1st, 2nd, 3rd or 6th frame and halving or quartering the resolution, with uncompressed versions of the same frame rates and sizes as controls.
- **Statistics.** Success rate, MAE and spectral SNR per window; cluster bootstrap over subjects (2000 resamples); every compressed version is compared with the uncompressed version of the same video, window by window.
- **Deep model** (phase 5, [`src/breathing/deep.py`](src/breathing/deep.py)).
  - Input: 64×64 frames at 10 frames/s with their frame-to-frame differences.
  - Network: a small per-frame 2D CNN and dilated temporal convolutions; loss 1 − Pearson correlation with the breathing waveform.
  - A sees only the uncompressed training videos. B sees, in every epoch, one of nine versions of each video: the uncompressed one and eight compressed ones.
  - Width and learning rate were tuned on a separate validation set; the epoch kept is the one with the lowest validation loss.
  - Its waveform goes through the same estimator as the classic measurements.

## Findings

1. **Breathing from motion barely notices compression (Q1).** On SCAMPS, M1 stays at 100% through H.264 CRF 38 (9 kbps) and both video-call ladders down to 125 kbps; it fails only at the last rungs, H.264 CRF 43 (86.9% [79.8, 92.9]) and H.265 CRF 43 (44.4% [35.4, 53.5]). On UBFC-rPPG its agreement stays at 98.8% or more on both video-call ladders down to 125 kbps.
2. **What fails first is the color signal, not the fast signal (Q2).**
   - At H.264 CRF 18 on SCAMPS, the success rate of M1 is unchanged, while M2 loses 17.2 points [6.1, 28.3]* and M3 27.3 points [19.2, 35.9]*. The SNR of the motion signal drops by 0.8 dB, that of the two color signals by 4.3 and 4.9 dB.
   - The slow and the fast color signals break at the same rung on both quality ladders. So breathing outlasts heart rate because it can be measured from motion, not because it is slow.
3. **How to spend the bits depends on the measurement and the codec (Q3).**
   - Motion hardly cares: on SCAMPS, M1 stays at 98–100% in all 72 compressed cells of the grid. On UBFC-rPPG its agreement dips only at quarter resolution, and as much without compression, so that is the resolution itself ([notes/04-compression.md](notes/04-compression.md), section 5).
   - For heart rate on UBFC-rPPG at 125 kbps, H.264 does better with fewer pixels: +16.1 points [9.7, 23.3]* at half resolution and +23.8 [15.9, 32.0]* with both frame rate and resolution halved. H.265 does worse at half resolution (−14.5 [−21.9, −7.3]*).
   - At the same 125 kbps, H.265 keeps a 60.9% heart-rate success rate where H.264 has 23.8%.
4. **Training with compressed videos helps a model, but does not beat simple head motion (Q4).**
   - On face-only SCAMPS, B beats A by 37–52 points at H.264 CRF 43 and H.265 CRF 38 and 43, significantly for every seed, and loses nothing on uncompressed video (both 100%).
   - Trained for 60 epochs, B ties M4: on none of the 25 settings does any seed differ significantly from M4. Trained for 30 epochs it was still behind at H.264 CRF 43 (−5.3 points, significant for 4 of 5 seeds), so that gap was undertraining.
   - On real UBFC-rPPG faces the models are less stable than M4: at H.264 CRF 43, M4 agrees with its uncompressed estimate in 87.7% [79.0, 95.1] of windows, B (30 epochs) in 48.4% on average over the seeds (44.4–54.3%).
   - The details and the things that went wrong are in [notes/05-improvement.md](notes/05-improvement.md).

## Limitations

- **SCAMPS is synthetic.** Its breathing is rendered as a pitch of the chest and head driven by the breathing waveform, and its faces compress very easily. M1 and M4 sit at the ceiling on uncompressed video, and real videos leave less margin. The compression test set has a still head.
- **The real-person breathing reference is derived from the pulse oximeter (PPG)**, because I did not use a public dataset with a respiration belt: COHFACE needs an agreement signed by a permanent staff member, and MAHNOB-HCI a signed end-user licence. It is usable in 12 of 81 UBFC-rPPG windows, so breathing on real people is judged by agreement (stability), not accuracy.
- **Few subjects**: 42 people in UBFC-rPPG and 100 SCAMPS test videos, without identity labels (each video is its own cluster in the bootstrap).
- **Compression is simulated with ffmpeg**, not taken from real video calls: one keyframe, no packet loss, no rate adaptation, and only H.264 and H.265.
- **Regions are fixed** per video and found on the uncompressed source. For face-only video, the crop rule cut above the mouth for 5 of the 42 UBFC-rPPG subjects; removing them does not change the conclusions ([notes/05-improvement.md](notes/05-improvement.md), section 6).
- **The deep model** was trained only on synthetic data, with one architecture and a small tuning grid; real faces are a different domain, as the UBFC-rPPG agreement shows.

## Reproducing

Python 3.10–3.13 and a system `ffmpeg`. Tests use only synthetic videos generated by code; the deep-model tests need PyTorch (`pip install -r requirements-train.txt`) and are skipped without it.

```bash
cd camera-breathing
pip install -r requirements-dev.txt && pip install -e . --no-deps
ruff check . && ruff format --check . && pytest
```

The experiments ran on Google Colab through two launcher notebooks: [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb) (CPU) and [notebooks/colab_gpu.ipynb](notebooks/colab_gpu.ipynb) (GPU). Datasets go straight into Colab and are deleted after use; only numbers are kept. Each run writes `results/<run_id>/` with its configuration, git commit, package versions and hardware, and resumes where it stopped.

| Step | Script and config | Runs |
|---|---|---|
| Uncompressed baseline (phase 3) | `scripts/baseline.py`, `configs/baseline_{scamps,ubfc}.yaml` | `20261122_{scamps,ubfc}_baseline_s0` |
| Compression ladders and allocation (phase 4) | `scripts/compression_experiment.py`, `configs/{ladders,allocation}_{scamps,ubfc}.yaml` | `20261123_{scamps,ubfc}_{ladders,allocation}_s0` |
| Face-only classic (phase 5) | `scripts/compression_experiment.py`, `configs/face_ladders_{scamps,ubfc}.yaml` | `20261127_{scamps,ubfc}_face-ladders_s0` |
| Deep-model inputs | `scripts/make_training_data.py`, `configs/deep_data_scamps.yaml` | `20261127_scamps_deep-data_s0` |
| Training | `scripts/train_model.py`, `configs/deep_train.yaml`, `configs/deep_train_long.yaml` | `20261128_scamps_deep-{tune,final}_s0`, `20261202_scamps_deep-final-long_s0` |
| Evaluation | `scripts/evaluate_model.py` | `20261128_{scamps,ubfc}_deep-eval_s0`, `20261203_scamps_deep-eval-long_s0` |
| Analysis | `analysis/compression_analysis.py`, `analysis/deep_analysis.py`, `analysis/summary.py` | `20261125_phase4_analysis`, `20261201_phase5_analysis`, `20261202_summary` |

The analysis scripts read only `results/` and run in seconds to minutes on a laptop: `python analysis/summary.py` rebuilds every number and figure on this page.

## Live demo

[patrickxuzihan.github.io/ml-lab](https://patrickxuzihan.github.io/ml-lab/) runs two of the measurements on a webcam: breathing from shoulder motion (M1) and heart rate from face color (M3). Each is measured twice, on the camera image and on a copy that the browser compresses and decodes in real time with WebCodecs (H.264, or VP8 where H.264 is missing) at a bitrate the viewer picks. MediaPipe pose finds the regions over the first seconds, as in the experiments. There is no server: the page is a few static files in [demo/](demo/), published by [a GitHub Actions workflow](../.github/workflows/pages.yml), and no frame leaves the device. MediaPipe and the pose model are served from the same site: the workflow downloads them with [scripts/fetch_demo_assets.sh](scripts/fetch_demo_assets.sh), checks their SHA-256 and adds them to the published files (they are not in git; Apache License 2.0, see [demo/third_party/](demo/third_party/)), so the page needs no third-party CDN.

The signal processing in [demo/dsp.js](demo/dsp.js) is the evaluation protocol rewritten in JavaScript: the regions, the global Lucas–Kanade flow, POS, the Butterworth band-pass and the periodogram peak. [tests/test_demo.py](tests/test_demo.py) feeds the same inputs to it and to the Python code and requires the same output (it needs Node.js and is skipped without it). The demo is an illustration, not an experiment: the browser's encoder is not x264 or x265, and a live webcam is not a test video.

To run it locally, serve the folder (`python -m http.server -d demo`) and open `http://localhost:8000`; browsers allow the camera on `localhost` and on HTTPS pages only. Without a local `demo/mediapipe/` (`bash scripts/fetch_demo_assets.sh demo/mediapipe`), the page loads MediaPipe from public CDNs.

## More

- Plan and phases: [GUIDE.md](GUIDE.md). Notes, in Chinese: datasets and licences ([00](notes/00-datasets.md)), data checks ([01](notes/01-data.md)), literature ([01](notes/01-literature.md)), protocol ([02](notes/02-protocol.md)), uncompressed baseline ([03](notes/03-baseline.md)), compression ([04](notes/04-compression.md)), deep model ([05](notes/05-improvement.md)), write-up and demo ([06](notes/06-writeup.md)).
- Public datasets only, used under their research licences; no images or video of real people are stored in this repository.
