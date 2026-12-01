# Deep model training (final): 20261202_scamps_deep-final-long_s0

Validation: every version of every validation video. Loss: 1 - Pearson correlation with the label; success: estimate within the tolerance of M4.

| Model | Variant | Width | LR | Seed | Parameters | Best epoch | Val loss | Val success (%) | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| A_w32_lr0.0003_s0 | A | 32 | 0.0003 | 0 | 662337 | 41 | 0.1247 | 89.7 | 43 |
| A_w32_lr0.0003_s1 | A | 32 | 0.0003 | 1 | 662337 | 48 | 0.1219 | 90.2 | 43 |
| A_w32_lr0.0003_s2 | A | 32 | 0.0003 | 2 | 662337 | 8 | 0.1187 | 92.8 | 43 |
| A_w32_lr0.0003_s3 | A | 32 | 0.0003 | 3 | 662337 | 39 | 0.1201 | 89.5 | 43 |
| A_w32_lr0.0003_s4 | A | 32 | 0.0003 | 4 | 662337 | 38 | 0.1232 | 90.1 | 84 |
| B_w32_lr0.001_s0 | B | 32 | 0.001 | 0 | 662337 | 55 | 0.0452 | 97.1 | 89 |
| B_w32_lr0.001_s1 | B | 32 | 0.001 | 1 | 662337 | 59 | 0.0477 | 96.6 | 89 |
| B_w32_lr0.001_s2 | B | 32 | 0.001 | 2 | 662337 | 50 | 0.0452 | 96.7 | 89 |
| B_w32_lr0.001_s3 | B | 32 | 0.001 | 3 | 662337 | 58 | 0.0445 | 96.7 | 89 |
| B_w32_lr0.001_s4 | B | 32 | 0.001 | 4 | 662337 | 44 | 0.0470 | 96.9 | 89 |

## Over seeds

| Variant | Models | Val success (%) mean [min, max] |
|---|---|---|
| A | 5 | 90.4 [89.5, 92.8] |
| B | 5 | 96.8 [96.6, 97.1] |
