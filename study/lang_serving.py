"""Serving cost per language, measured on the engine.

  python -m study.lang_serving [--url http://127.0.0.1:8000] [--concurrency 32]

Each language gets the same 64 passages (4 consecutive FLORES-200 devtest sentences each), so the content is
identical and only the language changes. A request asks the model to write the passage back; max_tokens is the
passage's own token count and ignore_eos is on, so every request generates exactly one passage worth of text in its
language. That isolates the cost of the language from the quality of the model's answer.

Reported per language: passages per second, output tokens per second, median latency, and how many such requests
fit in the KV cache at once.
"""
import argparse
import asyncio
import json
import os

import httpx

from bench.load_gen import run, summarize
from bench.make_trace import LANGS, flores
from engine.paths import MODEL_PATH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build(tok, code, n=64):
    sents = flores(code)
    items = []
    for i in range(n):
        passage = ' '.join(sents[4 * i:4 * i + 4])
        n_tok = len(tok(passage, add_special_tokens=False)['input_ids'])
        items.append({'id': i, 'prompt': 'Repeat the following text exactly.\n\n' + passage + '\n\n', 'max_tokens': n_tok})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:8000')
    ap.add_argument('--concurrency', type=int, default=32)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    stats = httpx.get(a.url + '/stats', timeout=10).json()
    kv_tokens = stats['kv_tokens']
    res = {}
    for code, name in LANGS.items():
        items = build(tok, code)
        recs, wall = asyncio.run(run(a.url, 'Qwen/Qwen3-1.7B', items, a.concurrency))
        s = summarize(recs, wall)
        ok = [r for r in recs if 'error' not in r]
        per_req = sum((r['prompt_tokens'] or 0) + r['completion_tokens'] for r in ok) / len(ok)
        s.update({'passages_per_s': round(len(ok) / wall, 3), 'mean_output_tokens': round(sum(r['completion_tokens'] for r in ok) / len(ok), 1),
                  'mean_request_tokens': round(per_req, 1), 'requests_fitting_in_kv': int(kv_tokens // per_req)})
        res[code] = s
        print(f'{name:10} passages/s {s["passages_per_s"]:.2f}  output tokens/passage {s["mean_output_tokens"]:.0f}  '
              f'e2e p50 {s["e2e_ms"]["p50"] / 1000:.1f}s  fit in KV {s["requests_fitting_in_kv"]}', flush=True)
    json.dump({'concurrency': a.concurrency, 'kv_tokens': kv_tokens, 'per_language': res},
              open(os.path.join(ROOT, 'results', 'lang_serving.json'), 'w'), indent=1)
    eng = res['eng_Latn']
    order = sorted(res, key=lambda c: res[c]['passages_per_s'], reverse=True)
    lines = ['# Serving cost per language (engine, continuous batching, Qwen3-1.7B)', '',
             f'Same 64 passages in each language, {a.concurrency} concurrent clients; each request generates the passage '
             'in its language. Relative columns compare with English.', '',
             '| Language | Output tokens per passage | Passages/s | vs English | Median latency (s) | vs English | Requests that fit in KV |',
             '|---|---|---|---|---|---|---|']
    for c in order:
        s = res[c]
        lines.append(f'| {LANGS[c]} | {s["mean_output_tokens"]:.0f} | {s["passages_per_s"]:.2f} | '
                     f'{s["passages_per_s"] / eng["passages_per_s"]:.2f}x | {s["e2e_ms"]["p50"] / 1000:.1f} | '
                     f'{s["e2e_ms"]["p50"] / eng["e2e_ms"]["p50"]:.1f}x | {s["requests_fitting_in_kv"]} |')
    open(os.path.join(ROOT, 'results', 'lang_serving.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
