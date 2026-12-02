"""Builds request traces for the benchmarks.

  python -m bench.make_trace mixed      256 requests, prompt 64-1024 tokens, output 32-384 tokens (uniform, seed 0)
  python -m bench.make_trace lang       the same 128 FLORES passages in several languages, for the language study

Prompt text comes from FLORES-200 (CC BY-SA 4.0). With ignore_eos the content does not change the work done; it only
needs to be real text so the tokenizer behaves as in practice.
"""
import json
import os
import random
import sys

from engine.paths import FLORES_DIR, MODEL_PATH

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'traces')

LANGS = {   # FLORES code -> name; Armenian is the focus, the rest give context across scripts and resource levels
    'eng_Latn': 'English', 'hye_Armn': 'Armenian', 'rus_Cyrl': 'Russian', 'deu_Latn': 'German', 'fra_Latn': 'French',
    'spa_Latn': 'Spanish', 'zho_Hans': 'Chinese', 'jpn_Jpan': 'Japanese', 'kor_Hang': 'Korean', 'arb_Arab': 'Arabic',
    'hin_Deva': 'Hindi', 'kat_Geor': 'Georgian', 'ell_Grek': 'Greek', 'heb_Hebr': 'Hebrew', 'tur_Latn': 'Turkish',
    'pes_Arab': 'Persian', 'ukr_Cyrl': 'Ukrainian', 'amh_Ethi': 'Amharic', 'tam_Taml': 'Tamil', 'swh_Latn': 'Swahili',
}


def flores(code, split='devtest'):
    return [l.rstrip('\n') for l in open(os.path.join(FLORES_DIR, split, f'{code}.{split}'), encoding='utf-8')]


def mixed(tok, n=256, seed=0):
    rnd = random.Random(seed)
    sents = flores('eng_Latn') + flores('eng_Latn', 'dev')
    ids_pool = []
    for s in sents:
        ids_pool += tok(s + ' ')['input_ids']
    items = []
    for i in range(n):
        lin, lout = rnd.randint(64, 1024), rnd.randint(32, 384)
        start = rnd.randint(0, len(ids_pool) - lin - 1)
        text = 'Continue the following text.\n\n' + tok.decode(ids_pool[start:start + lin - 8])
        items.append({'id': i, 'prompt': text, 'max_tokens': lout})
    return items


def sysprompt(tok, n=128, seed=1):
    """Chat-style requests that all share one ~800-token system prompt, each with its own ~100-token question."""
    rnd = random.Random(seed)
    sents = flores('eng_Latn', 'dev')
    system, i = '', 0
    while len(tok(system)['input_ids']) < 800:
        system += sents[i] + ' '
        i += 1
    rest = flores('eng_Latn')
    items = []
    for k in range(n):
        q = ' '.join(rest[4 * k:4 * k + 4])
        prompt = ('<|im_start|>system\nUse the following background.\n' + system + '<|im_end|>\n<|im_start|>user\n' + q +
                  '<|im_end|>\n<|im_start|>assistant\n')
        items.append({'id': k, 'prompt': prompt, 'max_tokens': rnd.randint(48, 96)})
    return items


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    os.makedirs(OUT, exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else 'mixed'
    if which == 'mixed':
        items = mixed(tok)
        with open(os.path.join(OUT, 'mixed.jsonl'), 'w', encoding='utf-8') as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + '\n')
        lens = [len(tok(it['prompt'])['input_ids']) for it in items]
        print(f'mixed: {len(items)} requests, prompt tokens mean {sum(lens) / len(lens):.0f}, '
              f'output tokens mean {sum(it["max_tokens"] for it in items) / len(items):.0f}')
    if which == 'sysprompt':
        items = sysprompt(tok)
        with open(os.path.join(OUT, 'sysprompt.jsonl'), 'w', encoding='utf-8') as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + '\n')
        lens = [len(tok(it['prompt'])['input_ids']) for it in items]
        print(f'sysprompt: {len(items)} requests, prompt tokens mean {sum(lens) / len(lens):.0f}')


if __name__ == '__main__':
    main()
