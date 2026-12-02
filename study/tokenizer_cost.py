"""How many tokens does the same content need in each language?

  python -m study.tokenizer_cost

FLORES-200 devtest: the same 1,012 sentences translated into each language, so content is constant and only the
language changes. For each tokenizer: mean tokens per sentence and the ratio to English (the "token premium": a
premium of 3 means three times the compute, KV-cache memory and generation time for the same answer).
Writes results/tokenizer_cost.json and results/tokenizer_cost.md.
"""
import json
import os

from bench.make_trace import LANGS, flores
from engine.paths import MODEL_PATH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENIZERS = {   # name shown in the report -> Hugging Face repo (tokenizer files only; all public, no login)
    'Qwen3 (served here, 152k vocab)': None,
    'Qwen3.5 (248k vocab)': 'Qwen/Qwen3.5-2B',
    'gpt-oss (o200k)': 'openai/gpt-oss-20b',
    'DeepSeek-V3.2 (128k vocab)': 'deepseek-ai/DeepSeek-V3.2',
}


def load(repo):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    if repo is None:
        return AutoTokenizer.from_pretrained(MODEL_PATH)
    path = snapshot_download(repo, allow_patterns=['tokenizer*', '*.tiktoken', 'special_tokens_map.json', 'vocab*',
                                                   'merges.txt'])
    return AutoTokenizer.from_pretrained(path)


def main():
    res = {}
    for name, repo in TOKENIZERS.items():
        try:
            tok = load(repo)
        except Exception as e:
            print(f'{name}: could not load ({type(e).__name__}: {str(e)[:120]})')
            continue
        per = {}
        for code in LANGS:
            sents = flores(code)
            n_tok = sum(len(tok(s, add_special_tokens=False)['input_ids']) for s in sents)
            n_chr = sum(len(s) for s in sents)
            per[code] = {'tokens_per_sentence': n_tok / len(sents), 'chars_per_token': n_chr / n_tok}
        eng = per['eng_Latn']['tokens_per_sentence']
        for code in per:
            per[code]['premium_vs_english'] = per[code]['tokens_per_sentence'] / eng
        res[name] = per
        print(f'{name}: Armenian premium {per["hye_Armn"]["premium_vs_english"]:.2f}x')
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, 'results', 'tokenizer_cost.json'), 'w'), indent=1)

    names = list(res)
    order = sorted(LANGS, key=lambda c: res[names[0]][c]['premium_vs_english'])
    lines = ['# Token premium: tokens for the same FLORES-200 sentence, relative to English', '',
             'Higher means more compute, KV-cache memory and generation time for the same content. '
             'Mean over the 1,012 devtest sentences.', '',
             '| Language | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for c in order:
        cells = [f'{res[n][c]["premium_vs_english"]:.2f}x ({res[n][c]["tokens_per_sentence"]:.0f})' for n in names]
        lines.append(f'| {LANGS[c]} | ' + ' | '.join(cells) + ' |')
    lines += ['', 'Cells: premium versus English (mean tokens per sentence).']
    open(os.path.join(ROOT, 'results', 'tokenizer_cost.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
