"""Closed-loop load generator for any OpenAI-compatible /v1/completions server (this engine, vLLM, the baseline).

  python -m bench.load_gen --url http://127.0.0.1:8000 --trace bench/traces/mixed.jsonl --concurrency 16 \
      --num-requests 128 --out results/raw/x.json

C clients each send a request, wait for the full streamed answer, then send the next. Every request uses greedy
decoding with ignore_eos, so each produces exactly max_tokens tokens and runs are comparable across servers.
"""
import argparse
import asyncio
import json
import statistics
import time

import httpx


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


async def one(client, url, model, item):
    body = {'model': model, 'prompt': item['prompt'], 'max_tokens': item['max_tokens'], 'temperature': 0,
            'stream': True, 'ignore_eos': True, 'stream_options': {'include_usage': True}}
    t0 = time.perf_counter()
    first, n_chunks, usage, err = None, 0, None, None
    try:
        async with client.stream('POST', url + '/v1/completions', json=body, timeout=None) as r:
            if r.status_code != 200:
                return {'error': f'HTTP {r.status_code}: {(await r.aread())[:200]!r}'}
            async for line in r.aiter_lines():
                if not line.startswith('data: ') or line == 'data: [DONE]':
                    continue
                d = json.loads(line[6:])
                if 'error' in d:
                    err = d['error']
                    break
                if d.get('usage'):
                    usage = d['usage']
                for c in d.get('choices', []):
                    if c.get('text'):
                        n_chunks += 1
                        if first is None:
                            first = time.perf_counter()
    except Exception as e:
        err = repr(e)
    t1 = time.perf_counter()
    out_tokens = (usage or {}).get('completion_tokens', item['max_tokens'])
    rec = {'id': item.get('id'), 'start': t0, 'end': t1, 'ttft': (first - t0) if first else None, 'e2e': t1 - t0,
           'prompt_tokens': (usage or {}).get('prompt_tokens'), 'completion_tokens': out_tokens, 'chunks': n_chunks}
    if first and out_tokens > 1:
        rec['tpot'] = (t1 - first) / (out_tokens - 1)
    if err:
        rec['error'] = err
    return rec


async def run(url, model, items, concurrency):
    q = asyncio.Queue()
    for it in items:
        q.put_nowait(it)
    recs = []
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency + 4)
    async with httpx.AsyncClient(limits=limits) as client:
        async def worker():
            while not q.empty():
                it = q.get_nowait()
                recs.append(await one(client, url, model, it))
        t0 = time.perf_counter()
        await asyncio.gather(*[worker() for _ in range(concurrency)])
        wall = time.perf_counter() - t0
    return recs, wall


def summarize(recs, wall):
    ok = [r for r in recs if 'error' not in r and r['ttft'] is not None]
    out_tok = sum(r['completion_tokens'] for r in ok)
    in_tok = sum(r['prompt_tokens'] or 0 for r in ok)
    s = {'requests': len(recs), 'ok': len(ok), 'errors': len(recs) - len(ok), 'wall_s': round(wall, 2),
         'req_per_s': round(len(ok) / wall, 3), 'output_tok_per_s': round(out_tok / wall, 1),
         'total_tok_per_s': round((out_tok + in_tok) / wall, 1)}
    for key in ('ttft', 'tpot', 'e2e'):
        xs = [r[key] for r in ok if r.get(key) is not None]
        if xs:
            s[key + '_ms'] = {'mean': round(1000 * statistics.mean(xs), 1), 'p50': round(1000 * pct(xs, 50), 1),
                              'p90': round(1000 * pct(xs, 90), 1), 'p99': round(1000 * pct(xs, 99), 1)}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:8000')
    ap.add_argument('--model', default='Qwen/Qwen3-1.7B')
    ap.add_argument('--trace', required=True)
    ap.add_argument('--concurrency', type=int, default=8)
    ap.add_argument('--num-requests', type=int, default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--label', default='')
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.trace, encoding='utf-8')]
    if a.num_requests:
        items = items[:a.num_requests]
    recs, wall = asyncio.run(run(a.url.rstrip('/'), a.model, items, a.concurrency))
    summ = summarize(recs, wall)
    stats = None
    try:
        stats = httpx.get(a.url.rstrip('/') + '/stats', timeout=5).json()
    except Exception:
        pass
    json.dump({'label': a.label, 'url': a.url, 'trace': a.trace, 'concurrency': a.concurrency, 'summary': summ,
               'server_stats': stats, 'requests': recs}, open(a.out, 'w'), indent=1)
    print(json.dumps({'label': a.label, 'concurrency': a.concurrency, **summ}))


if __name__ == '__main__':
    main()
