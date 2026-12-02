# 阶段 6：写作和演示——总表、README、简历和浏览器演示

本阶段把阶段 3–5 的结果整理成四样东西：

- **结果总表和图**：`results/20261202_summary/`，由 `analysis/summary.py` 从阶段 3–5 的结果算出。
  - `tables.md`：各条测量在每条阶梯上的失灵点、SCAMPS 各档压缩的成功率和配对变化、UBFC 的一致性、码率分配、深度模型。
  - `figures/compression_scamps.png`：成功率随压缩的变化，呼吸（运动、颜色）对比心率。
  - `figures/allocation_ubfc_heart.png`：码率分配的热力图。
- **项目 README**（英文）：顺序是一句话结论 → 结果图表 → 方法 → 发现 → 局限 → 复现方法。README 里的每个数字都能在 `results/` 里找到出处；不显著的差别都写明了不显著。
- **简历 bullet 草稿**：见下面第 1、2 节。
- **浏览器实时演示**：<https://patrickxuzihan.github.io/ml-lab/>，代码在 `demo/`，见第 5 节。

## 1. 简历 bullet（中文草稿）

**三条版**（适合项目经历一栏）：

- 研究视频压缩对摄像头测呼吸和测心率的影响（Python、NumPy/SciPy、MediaPipe、ffmpeg、PyTorch）：从零实现基于肩部光流的测呼吸和基于脸部颜色（POS）的测呼吸、测心率流程，在合成数据（SCAMPS，100 段）和真人数据（UBFC-rPPG，42 人）上系统测试 H.264/H.265 的 24 档压缩和 72 种码率分配组合，按受试者 bootstrap 给出 95% 置信区间。
- 发现压缩先破坏的是颜色信号，而不是频率快的信号：肩部运动测呼吸在 H.264 压到约 9 kbps 时成功率仍为 100%，脸部颜色测呼吸和测心率在第一档有损压缩（约 144 kbps）就分别下降 17 和 27 个百分点；同样 125 kbps 下，H.265 的心率成功率为 60.9%，H.264 只有 23.8%，而且降分辨率对 H.264 有利、对 H.265 不利。
- 针对只拍到脸的视频，用 PyTorch 训练压缩增强的呼吸模型（5 个随机种子）：重度压缩下比不增强的模型高 37–52 个百分点，并在统计上追平头部运动的经典方法；同时如实报告在真人视频上它不如经典方法稳定。

**可选的第四条**（演示）：

- 把测量流程用 JavaScript 重写成纯前端的浏览器实时演示（MediaPipe 网页版、WebCodecs）：摄像头画面在本机实时压缩、解码，并排显示压缩前后的呼吸和心率；画面不离开用户的设备，部署在 GitHub Pages，并用测试保证它和 Python 实现的结果一致。

**一句话版**（按 GUIDE 第 11 节的模板）：

> 研究视频压缩对摄像头测呼吸的影响（Python、MediaPipe、ffmpeg、PyTorch）：从零实现基于肩部运动的测呼吸和基于脸部颜色的测心率流程，在合成和真人数据上系统测试 H.264/H.265 不同码率下的误差；发现运动测呼吸远比颜色测量抗压缩（H.264 约 9 kbps 时成功率仍为 100%，颜色测量在约 144 kbps 就已失灵）；心率的最佳码率分配取决于编码器（125 kbps 时 H.264 降分辨率 +16.1 个百分点，H.265 −14.5）；通过压缩增强训练把重度压缩下的成功率提高 37–52 个百分点（5 个种子都显著）。

## 2. Resume bullets（英文草稿）

**Three bullets:**

- Studied how video compression affects camera-based breathing and heart-rate measurement (Python, NumPy/SciPy, MediaPipe, ffmpeg, PyTorch): built breathing (shoulder optical flow, face color) and heart-rate (face color, POS) pipelines from scratch and tested them on synthetic (SCAMPS, 100 videos) and real (UBFC-rPPG, 42 subjects) data under 24 H.264/H.265 compression settings and 72 bitrate-allocation settings, with subject-level bootstrap confidence intervals.
- Found that compression destroys color signals first, not fast signals: breathing from shoulder motion kept a 100% success rate down to ~9 kbps with H.264, while breathing and heart rate from face color lost 17 and 27 percentage points at the first lossy setting (~144 kbps); at 125 kbps, H.265 kept a 60.9% heart-rate success rate where H.264 had 23.8%, and lowering the resolution helped H.264 but hurt H.265.
- For face-only video, trained a breathing model with compression augmentation in PyTorch (5 seeds): 37–52 points better than the same model without augmentation under heavy compression, statistically tied with a classic head-motion method, and reported honestly that it is less stable than that method on real faces.

**Optional fourth bullet (demo):**

- Rewrote the pipeline in JavaScript as a browser-only live demo (MediaPipe, WebCodecs) that compresses the webcam image in real time and shows breathing and heart rate before and after compression; video never leaves the device, it is deployed on GitHub Pages, and tests check that it matches the Python implementation.

**One line (template of GUIDE section 11):**

> Studied how video compression affects camera-based breathing measurement (Python, MediaPipe, ffmpeg, PyTorch). Built breathing (shoulder motion) and heart-rate (skin color) pipelines from scratch and tested them under H.264/H.265 at a range of bitrates on synthetic and real videos; found that motion-based breathing is far more robust than color-based measurements (100% success at ~9 kbps, while color measurements broke down at ~144 kbps); the best bitrate allocation for heart rate depends on the codec (at 125 kbps, halving the resolution changed the success rate by +16.1 points with H.264 and −14.5 with H.265); compression-augmented training raised heavy-compression success by 37–52 points (significant for all 5 seeds).

## 3. 每个数字的出处

| 数字 | 含义 | 出处 |
|---|---|---|
| 100 段、42 人 | SCAMPS 测试视频、UBFC 受试者 | `results/20261202_summary/tables.md`「Uncompressed」 |
| 24 档 | 两个编码器的 CRF 阶梯（各 7 档）和码率阶梯（各 5 档） | `results/20261123_scamps_ladders_s0/summary.md`（每段 25 个设置，含未压缩） |
| 72 种 | 码率分配的压缩组合（2 个编码器 × 3 档码率 × 12 种帧率和分辨率） | `results/20261125_phase4_analysis/analysis.json`（`scamps_allocation.median_kbps`） |
| 约 9 kbps、100% | M1 在 x264 CRF 38 的中位码率和成功率 | `results/20261202_summary/tables.md`「SCAMPS: success rate」 |
| 约 144 kbps、17 和 27 个百分点 | x264 CRF 18 的中位码率，M2、M3 成功率的配对下降（−17.2、−27.3，CI 都不含 0） | 同上 |
| 60.9%、23.8% | UBFC 心率在 125 kbps 的成功率（H.265、H.264） | `results/20261202_summary/tables.md`「UBFC-rPPG」 |
| +16.1、−14.5 个百分点 | 125 kbps 时只减半分辨率对心率成功率的影响（H.264、H.265，CI 都不含 0） | `results/20261202_summary/tables.md`「Contrasts at 125 kbps」 |
| 37–52 个百分点 | 训练 60 轮时 B − A，在 x264 CRF 43、x265 CRF 38 和 43（5 个种子都显著） | `results/20261202_summary/tables.md`「Deep model」 |
| 统计上追平 | 训练 60 轮时，25 个设置里没有一个种子的 B − M4 显著 | 同上（最后一行） |
| 5 个种子 | A、B 各训练 5 次 | `results/20261202_scamps_deep-final-long_s0/summary.md` |

## 4. 措辞上的注意

- **「肩部」不是「胸部」**：GUIDE 第 11 节的模板写的是胸部运动，实际用的是肩部区域（`notes/01-data.md` 第 1 节决定以肩部区域为主）。
- **没有用 OpenCV**：光流是用 NumPy/SciPy 自己实现的（`notes/02-protocol.md` 第 3 节），简历里不写 OpenCV。
- **码率分配那一条只说心率**：模板里的「同等码率下某种帧率组合使呼吸误差降低」没有得到支持。运动测呼吸在所有组合下都几乎不变，没有可降低的误差（`notes/04-compression.md` 第 5 节）。
- **「追平」不是「超过」**：B 和 M4 的差别在 60 轮时都不显著；30 轮时 B 在 x264 CRF 43 还显著落后（`notes/05-improvement.md` 第 3.1 节）。
- **真人上的呼吸没有准确度结论**：UBFC 的呼吸参考只有 12/81 个窗口可用，真人上只能说「稳定」，不能说「准确」。

## 5. 浏览器实时演示

GUIDE 第 4.6 节的可选扩展，按第 2 节的要求做成纯前端、放在 GitHub Pages：<https://patrickxuzihan.github.io/ml-lab/>，代码在 `demo/`。

**做了什么**

- 摄像头画面从中间裁成 4:3，缩到 320×240（和 SCAMPS 视频一样大）再测量。
- 区域：开始的 4 秒用 MediaPipe 网页版的 pose（和实验同一个 `pose_landmarker_full` 模型），按协议每秒取 2 帧，用中位数定出肩部带和脸部框，之后固定不变。
- 每一帧算肩部带的全局光流（M1）和脸部框的平均颜色（M3）。
- 压缩：浏览器自带的 WebCodecs 把每一帧编码（H.264，浏览器没有时用 VP8），马上解码，在同样的区域上再测一次。码率可选（关、1000、250、125、60 kbps），关键帧间隔 250 帧，和 x264 的默认值一样；页面上显示实际码率。
- 每 0.5 秒用最近 30 秒（呼吸）和 10 秒（心率）的窗口估一次频率，显示原画面、压缩后和两者的差。没有参考信号，所以页面上的「峰值质量」是以估计值本身为参考算的 SNR，只用来提示这个估计靠不靠得住。

**和实验一致的地方**：`demo/dsp.js` 是评估协议的 JavaScript 重写，包括区域规则、光流、POS（1.6 秒窗口重叠相加）、线性去趋势、2 阶 Butterworth 零相位带通、Hann 周期图（至少 4096 点）和峰值的抛物线插值。`tests/test_demo.py` 把同样的输入分别交给 JavaScript 和 Python，要求带通输出、频率、SNR、光流、POS 和区域框都一致。

**和实验不同的地方**（所以演示里的数字不能当作结果）：

- 编码器是浏览器自带的（实时模式），不是 x264/x265；VP8 是实验里没有的编码器。
- 摄像头的帧间隔不均匀，先线性插值到均匀采样再估计；实验视频的帧率是固定的。
- 摄像头有自动曝光和自动白平衡，会改变脸的颜色；实验视频没有这个问题。
- 灰度用 float64 算（Python 用 float32），差别可以忽略。

**检查**

- `pytest tests/test_demo.py`：JavaScript 的单元测试，以及和 Python 的逐项对照。
- 把代码生成的合成视频（呼吸和心率已知，没有真人）当作浏览器的虚拟摄像头，在无头 Chromium 里跑完整个页面：原画面和压缩后的呼吸、心率都和已知频率一致，压缩后心率的峰值质量明显下降，呼吸的基本不变；切换码率、关闭压缩、深色模式和手机宽度也都正常。
- 合成画面里没有人，pose 能加载、能运行，但找不到人；真人身上的区域定位还要我自己打开页面确认。

**部署**：`.github/workflows/pages.yml` 在 main 上的 `camera-breathing/demo/` 有改动时，把这个文件夹发布到 GitHub Pages。第一次要在仓库的 Settings → Pages 里把 Source 设成 GitHub Actions。

**MediaPipe 放在本站**：最初页面从 jsDelivr 加载 MediaPipe 程序、从 storage.googleapis.com 加载 pose 模型。我第一次打开时页面一直停在加载模型：在连不上这两个网站的网络里（国内不开 VPN 时很常见），请求会一直挂着，不会报错。现在部署时由 `scripts/fetch_demo_assets.sh` 下载 `@mediapipe/tasks-vision` 0.10.14 和 `pose_landmarker_full.task`，核对 SHA-256 后放进网站的 `mediapipe/` 目录，页面优先从本站加载；本站没有这些文件时（比如在本地直接打开）才退回公开 CDN。这些文件都超过 5 MB，只在部署时下载，不进 git。

**许可**：MediaPipe 的程序包和 pose 模型都是 Apache License 2.0（程序包见 npm 上的 `package.json`，模型见它的模型卡 BlazePose GHUM 3D），允许转发，但要附上许可证。许可证全文和说明在 `demo/third_party/`，页面底部有链接。

**隐私**：所有计算都在浏览器的标签页里完成，视频不上传、不录制、不保存；页面的代码和 MediaPipe 模型都从本站下载，不向任何地方发送数据。

## 6. 没有做的

- **真呼吸带的真人验证**：带呼吸带的公开数据集都要签协议，这次没有用（`notes/05-improvement.md` 第 7 节）。
