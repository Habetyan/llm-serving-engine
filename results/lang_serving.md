# Serving cost per language (engine, continuous batching, Qwen3-1.7B)

Same 64 passages in each language, 32 concurrent clients; each request generates the passage in its language. Relative columns compare with English.

| Language | Output tokens per passage | Passages/s | vs English | Median latency (s) | vs English | Requests that fit in KV |
|---|---|---|---|---|---|---|
| English | 111 | 11.87 | 1.00x | 2.2 | 1.0x | 171 |
| Chinese | 124 | 9.45 | 0.80x | 2.6 | 1.2x | 153 |
| Japanese | 164 | 7.41 | 0.62x | 3.5 | 1.6x | 116 |
| Hebrew | 166 | 7.22 | 0.61x | 3.6 | 1.6x | 115 |
| Spanish | 169 | 7.14 | 0.60x | 3.7 | 1.7x | 113 |
| German | 173 | 7.07 | 0.60x | 4.0 | 1.8x | 111 |
| French | 175 | 6.76 | 0.57x | 3.9 | 1.8x | 109 |
| Arabic | 181 | 6.55 | 0.55x | 4.1 | 1.9x | 105 |
| Turkish | 177 | 6.50 | 0.55x | 4.0 | 1.8x | 108 |
| Korean | 187 | 6.07 | 0.51x | 4.2 | 1.9x | 102 |
| Russian | 200 | 5.55 | 0.47x | 4.5 | 2.1x | 95 |
| Swahili | 213 | 5.37 | 0.45x | 5.0 | 2.3x | 90 |
| Persian | 281 | 3.89 | 0.33x | 7.0 | 3.2x | 68 |
| Ukrainian | 281 | 3.84 | 0.32x | 7.1 | 3.2x | 68 |
| Amharic | 444 | 2.14 | 0.18x | 12.5 | 5.8x | 43 |
| Hindi | 482 | 1.92 | 0.16x | 14.1 | 6.5x | 40 |
| Greek | 543 | 1.62 | 0.14x | 16.4 | 7.5x | 35 |
| Georgian | 574 | 1.51 | 0.13x | 18.1 | 8.3x | 33 |
| Armenian | 589 | 1.48 | 0.12x | 18.3 | 8.4x | 32 |
| Tamil | 675 | 1.17 | 0.10x | 23.5 | 10.8x | 28 |
