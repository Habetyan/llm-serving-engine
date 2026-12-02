"""Times a prompt-processing step: N prompts of L tokens prefilled in one step, per prefill attention path.

  python -m bench.profile_prefill [num_prompts] [prompt_len]
"""
import random
import sys
import time

import torch

from engine.engine import Engine, SamplingParams


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    L = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    random.seed(0)
    prompts = [[random.randint(1000, 50000) for _ in range(L)] for _ in range(n)]
    quants = sys.argv[3].split(',') if len(sys.argv) > 3 else [None]
    for path, quant in [(p, q) for q in quants for p in ('loop', 'varlen')]:
        quant = None if quant in (None, 'bf16') else quant
        eng = Engine(num_blocks=1500, attn='triton', prefill_attn=path, max_batched_tokens=max(2048, n * L), quant=quant)
        times = []
        for rep in range(6):
            for p in prompts:
                eng.add(p, SamplingParams(max_tokens=1, ignore_eos=True))
            torch.cuda.synchronize()
            t = time.perf_counter()
            eng.step()              # all prompts prefilled in this one step, first tokens sampled
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
            while eng.has_work():
                eng.step()
        best = sorted(times[1:])[len(times[1:]) // 2]
        print(f'{path:6} {quant or "bf16":5}: {n} x {L}-token prompts in one step: {best * 1000:.1f} ms '
              f'({n * L / best:.0f} prompt tokens/s)', flush=True)
        del eng
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
