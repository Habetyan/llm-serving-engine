"""Does weight quantization hurt some languages more than others?

  python -m study.quant_by_language [num_sentences]

For each language: bits per character (BPC) of Qwen3-1.7B on FLORES-200 devtest sentences, with bf16 weights and
with round-to-nearest weight quantization (int8 per channel, int4 and int3 with groups of 128). Each sentence is
scored on its own after a newline token; BPC = total negative log-likelihood in bits / number of characters.
BPC is comparable across tokenizers and scripts; the quantity compared across languages is the relative increase
in BPC caused by quantization.
Writes results/quant_by_language.json and .md.
"""
import json
import math
import os
import sys
import time

import torch

from bench.make_trace import LANGS, flores
from engine.model import Qwen3Model
from engine.paths import MODEL_PATH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS = [None, 'fake-int8', 'fake-int4-g128', 'fake-int3-g128']
NEWLINE = 198


@torch.inference_mode()
def bpc(model, tok, sents, max_tokens_per_batch=8000):
    seqs = [[NEWLINE] + tok(s, add_special_tokens=False)['input_ids'] for s in sents]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    per_sent = [0.0] * len(seqs)                    # bits per sentence, for bootstrap intervals
    nll_bits, chars, i = 0.0, 0, 0
    while i < len(order):
        L = len(seqs[order[i]])
        j = i
        while j < len(order) and (j - i + 1) * max(L, len(seqs[order[j]])) <= max_tokens_per_batch:
            L = max(L, len(seqs[order[j]]))
            j += 1
        batch = [seqs[k] for k in order[i:j]]
        ids = torch.zeros(len(batch), L, dtype=torch.long)
        mask = torch.zeros(len(batch), L, dtype=torch.long)
        for r, s in enumerate(batch):
            ids[r, :len(s)] = torch.tensor(s)
            mask[r, :len(s)] = 1
        ids, mask = ids.cuda(), mask.cuda()
        h = model.forward_dense(ids, mask, return_hidden=True)[:, :-1].reshape(-1, model.cfg.hidden_size)
        tgt, m = ids[:, 1:].reshape(-1), mask[:, 1:].reshape(-1)
        keep = m.nonzero().flatten()
        rows = torch.arange(len(batch), device='cuda')[:, None].expand(len(batch), L - 1).reshape(-1)[keep]
        h, tgt = h[keep], tgt[keep]
        row_bits = torch.zeros(len(batch), device='cuda', dtype=torch.float64)
        for c in range(0, h.shape[0], 2048):          # full logits over 152k words would not fit in memory
            lg = torch.nn.functional.linear(h[c:c + 2048], model.lm_head).float()
            nll = -torch.log_softmax(lg, -1).gather(-1, tgt[c:c + 2048, None]).squeeze(-1) / math.log(2)
            row_bits.index_add_(0, rows[c:c + 2048], nll.double())
        nll_bits += float(row_bits.sum())
        for r, k in enumerate(order[i:j]):
            per_sent[k] = float(row_bits[r])
        chars += sum(len(sents[k]) for k in order[i:j])
        i = j
    return nll_bits / chars, per_sent


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--settings':
        # quick check of chosen settings on a few languages: --settings fp8,fake-int8 [n]
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_PATH)
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 150
        langs = ['eng_Latn', 'hye_Armn', 'rus_Cyrl', 'tam_Taml', 'zho_Hans']
        for q in [None] + sys.argv[2].split(','):
            model = Qwen3Model(MODEL_PATH, quant=q)
            print(q or 'bf16', {LANGS[c]: round(bpc(model, tok, flores(c)[:n])[0], 4) for c in langs}, flush=True)
            del model
            torch.cuda.empty_cache()
        return
    if len(sys.argv) > 1 and sys.argv[1] == '--table-only':
        d = json.load(open(os.path.join(ROOT, 'results', 'quant_by_language.json')))
        return write_table(d['bpc'], d['ci95_relative_increase'], d['sentences_per_language'])
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    data = {c: flores(c)[:n] for c in LANGS}
    res, per = {}, {}
    for q in SETTINGS:
        t0 = time.time()
        model = Qwen3Model(MODEL_PATH, quant=q)
        name = q or 'bf16'
        res[name], per[name] = {}, {}
        for c in LANGS:
            res[name][c], per[name][c] = bpc(model, tok, data[c])
        print(f'{name}: {time.time() - t0:.0f}s  Armenian BPC {res[name]["hye_Armn"]:.3f}  English {res[name]["eng_Latn"]:.3f}', flush=True)
        del model
        torch.cuda.empty_cache()
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    # 95% bootstrap intervals over sentences for the relative BPC increase (paired: same sentences in both settings)
    import numpy as np
    rng = np.random.default_rng(0)
    ci = {}
    for c in LANGS:
        ch = np.array([len(x) for x in data[c]], dtype=float)
        smp = rng.integers(0, len(ch), size=(2000, len(ch)))
        tot_ch = ch[smp].sum(1)
        b = np.array(per['bf16'][c])[smp].sum(1) / tot_ch
        for q in res:
            if q == 'bf16':
                continue
            rel = np.sort((np.array(per[q][c])[smp].sum(1) / tot_ch - b) / b)
            ci.setdefault(q, {})[c] = [float(rel[50]), float(rel[1949])]
    json.dump({'sentences_per_language': n, 'bpc': res, 'ci95_relative_increase': ci},
              open(os.path.join(ROOT, 'results', 'quant_by_language.json'), 'w'), indent=1)

    write_table(res, ci, n)


def write_table(res, ci, n):
    base = res['bf16']
    quants = [q for q in res if q != 'bf16']
    order = sorted(LANGS, key=lambda c: (res['fake-int4-g128'][c] - base[c]) / base[c])
    lines = ['# Quantization damage by language (Qwen3-1.7B, round-to-nearest weight quantization)', '',
             f'Bits per character on the first {n} FLORES-200 devtest sentences of each language. Cells: BPC, then the '
             'relative increase over bf16. Sorted by the int4 increase.', '',
             '| Language | bf16 BPC | ' + ' | '.join(quants) + ' |', '|---|---|' + '---|' * len(quants)]
    for c in order:
        cells = [f'{res[q][c]:.3f} ({100 * (res[q][c] - base[c]) / base[c]:+.1f}%, 95% CI {100 * ci[q][c][0]:+.1f} to '
                 f'{100 * ci[q][c][1]:+.1f})' for q in quants]
        lines.append(f'| {LANGS[c]} | {base[c]:.3f} | ' + ' | '.join(cells) + ' |')
    open(os.path.join(ROOT, 'results', 'quant_by_language.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
