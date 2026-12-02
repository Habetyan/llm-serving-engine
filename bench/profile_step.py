"""Times one decode step and shows where GPU time goes.

  python -m bench.profile_step [num_seqs] [prompt_len]
"""
import random
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

from engine.engine import Engine, SamplingParams


def main():
    n_seqs = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    plen = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    variant = sys.argv[3] if len(sys.argv) > 3 else 'torch'          # torch | triton | graphs
    quant = sys.argv[4] if len(sys.argv) > 4 else None
    eng = Engine(num_blocks=1500, attn='torch' if variant == 'torch' else 'triton', cuda_graphs=variant == 'graphs',
                 quant=quant)
    random.seed(0)
    for _ in range(n_seqs):
        eng.add([random.randint(1000, 50000) for _ in range(plen)], SamplingParams(max_tokens=400, ignore_eos=True))
    while eng.waiting or any(s.num_computed < len(s.all_ids) - 1 for s in eng.running):
        eng.step()
    for _ in range(5):
        eng.step()
    torch.cuda.synchronize()
    n = 20
    t = time.perf_counter()
    for _ in range(n):
        eng.step()
    torch.cuda.synchronize()
    print(f'decode step, {n_seqs} seqs, context ~{plen}: {(time.perf_counter() - t) / n * 1000:.1f} ms')
    if eng.graphs is not None:
        return
    t = time.perf_counter()
    for _ in range(n):
        b = eng._build(eng._schedule())
    torch.cuda.synchronize()
    print(f'  schedule + build: {(time.perf_counter() - t) / n * 1000:.1f} ms')
    input_ids, positions, meta, rows, _ = b
    t = time.perf_counter()
    for _ in range(n):
        eng.model.forward_paged(input_ids, positions, eng.kv, meta, rows)
    torch.cuda.synchronize()
    print(f'  model forward: {(time.perf_counter() - t) / n * 1000:.1f} ms')
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            eng.model.forward_paged(input_ids, positions, eng.kv, meta, rows)
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=14, max_name_column_width=50))


if __name__ == '__main__':
    main()
