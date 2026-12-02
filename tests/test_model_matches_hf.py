"""Checks the from-scratch Qwen3 against transformers on the same weights.

Run: python -m tests.test_model_matches_hf
Pass criteria: logits close within bf16 noise, and identical greedy continuations on a set of prompts.
"""
import sys
import time

import torch

from engine.model import Qwen3Model
from engine.paths import MODEL_PATH

PROMPTS = [
    'The capital of France is',
    'def fibonacci(n):',
    'Երևանը Հայաստանի',
    'Москва — столица',
    'In 1969, the first person to walk on the Moon was',
    'Translate to German: The weather is nice today.',
    'Write a haiku about autumn:',
    '1, 1, 2, 3, 5, 8, 13,',
]


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    ours = Qwen3Model(MODEL_PATH)
    hf = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16).cuda().eval()

    worst = 0.0
    greedy_same = 0
    for p in PROMPTS:
        ids = torch.tensor([tok(p)['input_ids']], device='cuda')
        with torch.inference_mode():
            a = ours.forward_dense(ids)[0]
            b = hf(ids).logits[0].float()
        diff = (a - b).abs().max().item()
        rel = diff / b.abs().max().item()
        worst = max(worst, rel)
        same_top = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
        # 20 greedy tokens each way
        x = ids.clone()
        for _ in range(20):
            nxt = ours.forward_dense(x)[0, -1].argmax()
            x = torch.cat([x, nxt.view(1, 1)], dim=1)
        with torch.inference_mode():
            y = hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=20, do_sample=False, use_cache=False)
        ok = torch.equal(x, y[:, :x.shape[1]])
        greedy_same += ok
        print(f'{p[:40]!r:44} max|diff| {diff:.3f} (rel {rel:.4f}) argmax agree {same_top:.2%} greedy-20 same: {ok}')
    print(f'worst relative logit difference {worst:.4f}; greedy identical on {greedy_same}/{len(PROMPTS)} prompts')
    return 0 if worst < 0.05 and greedy_same >= len(PROMPTS) - 1 else 1


if __name__ == '__main__':
    sys.exit(main())
