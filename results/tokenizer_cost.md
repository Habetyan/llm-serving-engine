# Token premium: tokens for the same FLORES-200 sentence, relative to English

Higher means more compute, KV-cache memory and generation time for the same content. Mean over the 1,012 devtest sentences.

| Language | Qwen3 (served here, 152k vocab) | Qwen3.5 (248k vocab) | gpt-oss (o200k) | DeepSeek-V3.2 (128k vocab) |
|---|---|---|---|---|
| English | 1.00x (27) | 1.00x (27) | 1.00x (27) | 1.00x (27) |
| Chinese | 1.00x (27) | 0.91x (25) | 1.25x (33) | 0.94x (25) |
| Japanese | 1.40x (38) | 1.16x (32) | 1.66x (44) | 1.42x (38) |
| Hebrew | 1.47x (40) | 1.83x (50) | 1.48x (39) | 1.77x (47) |
| Spanish | 1.52x (42) | 1.32x (36) | 1.32x (35) | 1.50x (40) |
| German | 1.56x (43) | 1.31x (36) | 1.31x (35) | 1.51x (40) |
| French | 1.58x (43) | 1.40x (38) | 1.37x (36) | 1.55x (41) |
| Turkish | 1.62x (44) | 1.43x (39) | 1.43x (38) | 2.04x (55) |
| Arabic | 1.63x (44) | 1.31x (36) | 1.38x (37) | 1.62x (43) |
| Korean | 1.63x (44) | 1.23x (33) | 1.47x (39) | 1.64x (44) |
| Russian | 1.75x (48) | 1.36x (37) | 1.42x (38) | 1.58x (42) |
| Swahili | 1.94x (53) | 1.82x (50) | 1.49x (39) | 1.94x (52) |
| Ukrainian | 2.50x (68) | 1.74x (47) | 1.75x (46) | 2.16x (58) |
| Persian | 2.58x (70) | 1.59x (43) | 1.53x (41) | 1.79x (48) |
| Amharic | 4.05x (110) | 4.38x (119) | 5.78x (153) | 5.97x (160) |
| Hindi | 4.42x (121) | 2.01x (55) | 1.57x (42) | 2.80x (75) |
| Greek | 4.91x (134) | 2.12x (58) | 2.14x (57) | 2.69x (72) |
| Georgian | 5.19x (142) | 2.95x (80) | 1.79x (47) | 3.91x (105) |
| Armenian | 5.27x (144) | 3.64x (99) | 1.79x (47) | 3.01x (81) |
| Tamil | 6.11x (167) | 2.59x (70) | 1.98x (53) | 3.07x (82) |

Cells: premium versus English (mean tokens per sentence).
