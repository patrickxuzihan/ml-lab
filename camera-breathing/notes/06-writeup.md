# 阶段 6：写作——总表、README 和简历

本阶段把阶段 3–5 的结果整理成三样东西：

- **结果总表和图**：`results/20261202_summary/`，由 `analysis/summary.py` 从阶段 3–5 的结果算出。
  - `tables.md`：各条测量在每条阶梯上的失灵点、SCAMPS 各档压缩的成功率和配对变化、UBFC 的一致性、码率分配、深度模型。
  - `figures/compression_scamps.png`：成功率随压缩的变化，呼吸（运动、颜色）对比心率。
  - `figures/allocation_ubfc_heart.png`：码率分配的热力图。
- **项目 README**（英文）：顺序是一句话结论 → 结果图表 → 方法 → 发现 → 局限 → 复现方法。README 里的每个数字都能在 `results/` 里找到出处；不显著的差别都写明了不显著。
- **简历 bullet 草稿**：见下面第 1、2 节。

## 1. 简历 bullet（中文草稿）

**三条版**（适合项目经历一栏）：

- 研究视频压缩对摄像头测呼吸和测心率的影响（Python、NumPy/SciPy、MediaPipe、ffmpeg、PyTorch）：从零实现基于肩部光流的测呼吸和基于脸部颜色（POS）的测呼吸、测心率流程，在合成数据（SCAMPS，100 段）和真人数据（UBFC-rPPG，42 人）上系统测试 H.264/H.265 的 24 档压缩和 72 种码率分配组合，按受试者 bootstrap 给出 95% 置信区间。
- 发现压缩先破坏的是颜色信号，而不是频率快的信号：肩部运动测呼吸在 H.264 压到约 9 kbps 时成功率仍为 100%，脸部颜色测呼吸和测心率在第一档有损压缩（约 144 kbps）就分别下降 17 和 27 个百分点；同样 125 kbps 下，H.265 的心率成功率为 60.9%，H.264 只有 23.8%，而且降分辨率对 H.264 有利、对 H.265 不利。
- 针对只拍到脸的视频，用 PyTorch 训练压缩增强的呼吸模型（5 个随机种子）：重度压缩下比不增强的模型高 37–52 个百分点，并在统计上追平头部运动的经典方法；同时如实报告在真人视频上它不如经典方法稳定。

**一句话版**（按 GUIDE 第 11 节的模板）：

> 研究视频压缩对摄像头测呼吸的影响（Python、MediaPipe、ffmpeg、PyTorch）：从零实现基于肩部运动的测呼吸和基于脸部颜色的测心率流程，在合成和真人数据上系统测试 H.264/H.265 不同码率下的误差；发现运动测呼吸远比颜色测量抗压缩（H.264 约 9 kbps 时成功率仍为 100%，颜色测量在约 144 kbps 就已失灵）；心率的最佳码率分配取决于编码器（125 kbps 时 H.264 降分辨率 +16.1 个百分点，H.265 −14.5）；通过压缩增强训练把重度压缩下的成功率提高 37–52 个百分点（5 个种子都显著）。

## 2. Resume bullets（英文草稿）

**Three bullets:**

- Studied how video compression affects camera-based breathing and heart-rate measurement (Python, NumPy/SciPy, MediaPipe, ffmpeg, PyTorch): built breathing (shoulder optical flow, face color) and heart-rate (face color, POS) pipelines from scratch and tested them on synthetic (SCAMPS, 100 videos) and real (UBFC-rPPG, 42 subjects) data under 24 H.264/H.265 compression settings and 72 bitrate-allocation settings, with subject-level bootstrap confidence intervals.
- Found that compression destroys color signals first, not fast signals: breathing from shoulder motion kept a 100% success rate down to ~9 kbps with H.264, while breathing and heart rate from face color lost 17 and 27 percentage points at the first lossy setting (~144 kbps); at 125 kbps, H.265 kept a 60.9% heart-rate success rate where H.264 had 23.8%, and lowering the resolution helped H.264 but hurt H.265.
- For face-only video, trained a breathing model with compression augmentation in PyTorch (5 seeds): 37–52 points better than the same model without augmentation under heavy compression, statistically tied with a classic head-motion method, and reported honestly that it is less stable than that method on real faces.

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

## 5. 没有做的

- **浏览器实时演示**（GUIDE 第 4.6 节，可选）：这次没有做。
- **真呼吸带的真人验证**：带呼吸带的公开数据集都要签协议，这次没有用（`notes/05-improvement.md` 第 7 节）。
