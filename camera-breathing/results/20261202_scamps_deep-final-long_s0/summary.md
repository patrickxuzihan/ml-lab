# Deep model training (final): 20261202_scamps_deep-final-long_s0

Validation: every version of every validation video. Loss: 1 - Pearson correlation with the label; success: estimate within the tolerance of M4.

| Model | Variant | Width | LR | Seed | Parameters | Best epoch | Val loss | Val success (%) | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| A_w32_lr0.0003_s0 | A | 32 | 0.0003 | 0 | 662337 | 41 | 0.1247 | 89.7 | 43 |
| A_w32_lr0.0003_s1 | A | 32 | 0.0003 | 1 | 662337 | 48 | 0.1219 | 90.2 | 43 |
| A_w32_lr0.0003_s2 | A | 32 | 0.0003 | 2 | 662337 | 8 | 0.1187 | 92.8 | 43 |
| A_w32_lr0.0003_s3 | A | 32 | 0.0003 | 3 | 662337 | 39 | 0.1201 | 89.5 | 43 |

## Over seeds

| Variant | Models | Val success (%) mean [min, max] |
|---|---|---|
| A | 4 | 90.5 [89.5, 92.8] |
