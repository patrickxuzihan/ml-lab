# Deep model training (tune): 20261128_scamps_deep-tune_s0

Validation: every version of every validation video. Loss: 1 - Pearson correlation with the label; success: estimate within the tolerance of M4.

| Model | Variant | Width | LR | Seed | Parameters | Best epoch | Val loss | Val success (%) | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| A_w8_lr0.0003_s0 | A | 8 | 0.0003 | 0 | 42129 | 5 | 0.1645 | 92.6 | 26 |
| A_w8_lr0.001_s0 | A | 8 | 0.001 | 0 | 42129 | 10 | 0.1381 | 92.8 | 17 |
| A_w16_lr0.0003_s0 | A | 16 | 0.0003 | 0 | 166561 | 16 | 0.1339 | 92.2 | 18 |
| A_w16_lr0.001_s0 | A | 16 | 0.001 | 0 | 166561 | 2 | 0.1338 | 94.7 | 18 |
| A_w32_lr0.0003_s0 | A | 32 | 0.0003 | 0 | 662337 | 2 | 0.1280 | 93.8 | 21 |
| A_w32_lr0.001_s0 | A | 32 | 0.001 | 0 | 662337 | 1 | 0.1354 | 94.0 | 21 |
| B_w8_lr0.0003_s0 | B | 8 | 0.0003 | 0 | 42129 | 15 | 0.1034 | 95.9 | 17 |
| B_w8_lr0.001_s0 | B | 8 | 0.001 | 0 | 42129 | 23 | 0.0756 | 95.8 | 17 |
| B_w16_lr0.0003_s0 | B | 16 | 0.0003 | 0 | 166561 | 28 | 0.0780 | 95.7 | 19 |
| B_w16_lr0.001_s0 | B | 16 | 0.001 | 0 | 166561 | 28 | 0.0621 | 96.1 | 19 |
| B_w32_lr0.0003_s0 | B | 32 | 0.0003 | 0 | 662337 | 28 | 0.0612 | 96.3 | 21 |
| B_w32_lr0.001_s0 | B | 32 | 0.001 | 0 | 662337 | 29 | 0.0538 | 96.8 | 21 |

## Chosen for the final stage

- A: width 32, learning rate 0.0003 (A_w32_lr0.0003_s0)
- B: width 32, learning rate 0.001 (B_w32_lr0.001_s0)
