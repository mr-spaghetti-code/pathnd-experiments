# Best setup from existing runs (sealed donors)

All numbers models are leave-one-donor-out; blend weights are nested (chosen without the scored donor). HALO-LOO uses lab quantification that a new bank would not have.

## Braak (n=44 sealed donors done by all LLM arms)

| method | MAE [95% CI] | exact | within1 | Spearman |
|---|---|---|---|---|
| blend navigator v1 + numbers+ (nested w) | 0.36 [0.20, 0.52] | 0.66 | 0.98 | 0.81 |
| embedding probe dinov2_l@256 | 0.36 [0.20, 0.52] | 0.66 | 0.98 | 0.81 |
| embedding probe midnight@256 | 0.36 [0.20, 0.52] | 0.68 | 0.95 | 0.81 |
| burden-LOO | 0.41 [0.25, 0.59] | 0.64 | 0.95 | 0.75 |
| blend fable plain + numbers+ (nested w) | 0.43 [0.27, 0.61] | 0.61 | 0.95 | 0.77 |
| HALO-LOO (lab data) | 0.45 [0.23, 0.73] | 0.70 | 0.91 | 0.74 |
| blend fable+tools + numbers+ (nested w) | 0.45 [0.30, 0.61] | 0.57 | 0.98 | 0.75 |
| numbers+ (burden+embeddings, LOO) | 0.45 [0.30, 0.64] | 0.59 | 0.95 | 0.72 |
| fable plain | 0.48 [0.27, 0.68] | 0.61 | 0.91 | 0.86 |
| ensemble fable plain + v1 (avg probs) | 0.50 [0.32, 0.70] | 0.59 | 0.91 | 0.85 |
| navigator v1 | 0.55 [0.34, 0.75] | 0.55 | 0.91 | 0.83 |
| majority prior | 0.66 [0.43, 0.91] | 0.48 | 0.91 | nan |
| fable+tools | 0.70 [0.45, 0.95] | 0.50 | 0.84 | 0.82 |

Median nested blend weight on the LLM: fable plain 0.10, navigator v1 0.10, fable+tools 0.05

Best (blend navigator v1 + numbers+ (nested w)) minus fable plain: -0.11 [-0.30, +0.07]

Best (blend navigator v1 + numbers+ (nested w)) minus numbers+ (burden+embeddings, LOO): -0.09 [-0.23, +0.02]

## CERAD (n=55 sealed donors done by all LLM arms)

| method | MAE [95% CI] | exact | within1 | Spearman |
|---|---|---|---|---|
| HALO-LOO (lab data) | 0.40 [0.24, 0.58] | 0.67 | 0.95 | 0.77 |
| blend navigator v1 + numbers+ (nested w) | 0.45 [0.29, 0.64] | 0.62 | 0.93 | 0.63 |
| burden-LOO | 0.55 [0.36, 0.75] | 0.58 | 0.87 | 0.57 |
| ensemble fable plain + v1 (avg probs) | 0.55 [0.36, 0.75] | 0.58 | 0.87 | 0.59 |
| fable+tools | 0.55 [0.35, 0.76] | 0.60 | 0.87 | 0.54 |
| blend fable plain + numbers+ (nested w) | 0.56 [0.40, 0.73] | 0.49 | 0.95 | 0.58 |
| navigator v1 | 0.56 [0.38, 0.76] | 0.56 | 0.87 | 0.62 |
| fable plain | 0.58 [0.40, 0.78] | 0.55 | 0.87 | 0.59 |
| numbers+ (burden+embeddings, LOO) | 0.69 [0.49, 0.93] | 0.51 | 0.82 | 0.44 |
| blend fable+tools + numbers+ (nested w) | 0.71 [0.56, 0.87] | 0.36 | 0.93 | 0.44 |
| embedding probe dinov2_s@256 | 0.75 [0.56, 0.95] | 0.42 | 0.84 | 0.40 |
| embedding probe dinov2_l@256 | 0.78 [0.58, 0.96] | 0.38 | 0.84 | 0.35 |
| majority prior | 1.05 [0.75, 1.35] | 0.42 | 0.71 | nan |

Median nested blend weight on the LLM: fable plain 0.65, navigator v1 0.80, fable+tools 0.50

Best (HALO-LOO (lab data)) minus fable plain: -0.18 [-0.40, +0.04]

Best (HALO-LOO (lab data)) minus numbers+ (burden+embeddings, LOO): -0.29 [-0.56, -0.04]

## Thal-lite (n=55 sealed donors done by all LLM arms)

| method | MAE [95% CI] | exact | within1 | Spearman |
|---|---|---|---|---|
| ensemble fable plain + v1 (avg probs) | 0.05 [0.00, 0.13] | 0.95 | 1.00 | 1.00 |
| fable plain | 0.05 [0.00, 0.13] | 0.95 | 1.00 | 0.94 |
| navigator v1 | 0.05 [0.00, 0.13] | 0.95 | 1.00 | 1.00 |
| blend fable plain + numbers+ (nested w) | 0.07 [0.02, 0.15] | 0.93 | 1.00 | 0.94 |
| blend navigator v1 + numbers+ (nested w) | 0.07 [0.02, 0.15] | 0.93 | 1.00 | 0.99 |
| fable+tools | 0.07 [0.02, 0.15] | 0.93 | 1.00 | 0.94 |
| blend fable+tools + numbers+ (nested w) | 0.09 [0.02, 0.18] | 0.91 | 1.00 | 0.89 |
| HALO-LOO (lab data) | 0.11 [0.02, 0.22] | 0.91 | 0.98 | 0.85 |
| burden-LOO | 0.22 [0.07, 0.38] | 0.87 | 0.91 | 0.58 |
| embedding probe dinov2_s@256 | 0.24 [0.11, 0.38] | 0.82 | 0.95 | 0.40 |
| majority prior | 0.24 [0.09, 0.40] | 0.85 | 0.91 | nan |
| embedding probe neurofm@256 | 0.25 [0.13, 0.40] | 0.78 | 0.96 | 0.38 |
| numbers+ (burden+embeddings, LOO) | 0.31 [0.15, 0.51] | 0.82 | 0.87 | 0.43 |

Median nested blend weight on the LLM: fable plain 0.80, navigator v1 1.00, fable+tools 0.85

Best (ensemble fable plain + v1 (avg probs)) minus fable plain: +0.00 [+0.00, +0.00]

Best (ensemble fable plain + v1 (avg probs)) minus numbers+ (burden+embeddings, LOO): -0.25 [-0.44, -0.09]
