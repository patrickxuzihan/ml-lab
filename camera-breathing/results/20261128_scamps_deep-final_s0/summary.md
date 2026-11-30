# Deep model training (final): 20261128_scamps_deep-final_s0

Validation: every version of every validation video. Loss: 1 - Pearson correlation with the label; success: estimate within the tolerance of M4.

| Model | Variant | Width | LR | Seed | Parameters | Best epoch | Val loss | Val success (%) | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| A_w32_lr0.0003_s0 | A | 32 | 0.0003 | 0 | 662337 | 2 | 0.1280 | 93.8 | 22 |
| A_w32_lr0.0003_s1 | A | 32 | 0.0003 | 1 | 662337 | 2 | 0.1176 | 94.1 | 22 |
| A_w32_lr0.0003_s2 | A | 32 | 0.0003 | 2 | 662337 | 8 | 0.1187 | 92.7 | 22 |
| A_w32_lr0.0003_s3 | A | 32 | 0.0003 | 3 | 662337 | 5 | 0.1368 | 92.5 | 22 |
| A_w32_lr0.0003_s4 | A | 32 | 0.0003 | 4 | 662337 | 3 | 0.1320 | 94.1 | 22 |
| B_w32_lr0.001_s0 | B | 32 | 0.001 | 0 | 662337 | 29 | 0.0538 | 96.8 | 22 |
| B_w32_lr0.001_s1 | B | 32 | 0.001 | 1 | 662337 | 28 | 0.0556 | 96.2 | 22 |
| B_w32_lr0.001_s2 | B | 32 | 0.001 | 2 | 662337 | 29 | 0.0525 | 96.5 | 22 |
| B_w32_lr0.001_s3 | B | 32 | 0.001 | 3 | 662337 | 28 | 0.0550 | 96.4 | 22 |
| B_w32_lr0.001_s4 | B | 32 | 0.001 | 4 | 662337 | 28 | 0.0524 | 96.9 | 22 |

## Over seeds

| Variant | Models | Val success (%) mean [min, max] |
|---|---|---|
| A | 5 | 93.5 [92.5, 94.1] |
| B | 5 | 96.5 [96.2, 96.9] |
