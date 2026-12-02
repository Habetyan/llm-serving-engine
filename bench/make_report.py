"""Turns results/*.json into plots (results/plots/) and the tables in results/summary.md.

  python -m bench.make_report
"""
import glob
import json
import os
import re

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from bench.make_trace import LANGS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
PLOTS = os.path.join(RES, 'plots')

NAMES = {'hf': 'transformers generate (no batching)', 'static': 'this engine, static batching',
         'continuous': 'this engine, continuous batching', 'int8': 'this engine, continuous + INT8 weights',
         'triton': 'this engine, continuous + Triton paged attention',
         'triton_int8': 'this engine, Triton attention + INT8 weights',
         'graphs': 'this engine, Triton attention + CUDA graphs',
         'graphs_int8': 'this engine, Triton + CUDA graphs + INT8 weights', 'vllm': 'vLLM 0.34',
         'vllm_fp8': 'vLLM 0.34, FP8 weights'}
COLORS = {'hf': '#9aa0a6', 'static': '#e8a33d', 'continuous': '#f48fb1', 'int8': '#7b1fa2', 'triton': '#e91e63',
          'triton_int8': '#4a148c', 'graphs': '#ad1457', 'graphs_int8': '#ad1457', 'vllm': '#1a73e8',
          'vllm_fp8': '#1a73e8', 'graphs_compile': '#ad1457', 'graphs_int8_compile': '#ad1457'}
# The final engine configuration: Triton attention, CUDA graphs, element-wise ops fused with torch.compile.
FINAL = {'bf16': 'graphs_compile', 'int8': 'graphs_int8_compile'}
H2H_LABEL = {'graphs_compile': 'this engine, bf16', 'graphs_compile_kvmatch': "this engine, bf16, vLLM's KV size (22,016 tokens)",
             'vllm': 'vLLM 0.34, bf16', 'graphs_int8_compile': 'this engine, INT8 weights',
             'graphs_int8_compile_kvmatch': "this engine, INT8, vLLM's KV size (34,304 tokens)", 'vllm_fp8': 'vLLM 0.34, FP8 weights'}
H2H_ORDER = ('graphs_compile', 'graphs_compile_kvmatch', 'vllm', 'graphs_int8_compile', 'graphs_int8_compile_kvmatch', 'vllm_fp8')


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc='left', fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#e5e5e5', linewidth=0.8)
    ax.set_axisbelow(True)


def load_sweep():
    runs = {}
    for f in glob.glob(os.path.join(RES, 'raw', '*_c*.json')):
        m = re.match(r'(.+)_c(\d+)\.json', os.path.basename(f))
        if m.group(1).startswith('prefix_') or m.group(1).startswith('h2h_'):
            continue
        d = json.load(open(f))
        runs.setdefault(m.group(1), {})[int(m.group(2))] = d
    return runs


def load_h2h():
    """Repeated head-to-head runs: {config: {clients: [summary, ...]}}."""
    runs = {}
    for f in glob.glob(os.path.join(RES, 'raw', 'h2h_*_r*_c*.json')):
        m = re.match(r'h2h_(.+)_r(\d+)_c(\d+)\.json', os.path.basename(f))
        runs.setdefault(m.group(1), {}).setdefault(int(m.group(3)), []).append(json.load(open(f))['summary'])
    return runs


def mean_of(sums, *keys):
    vals = []
    for s in sums:
        for k in keys:
            s = s[k]
        vals.append(s)
    return sum(vals) / len(vals), min(vals), max(vals)


def _lines(ax_row, runs, keys, styles):
    for k in keys:
        if k not in runs:
            continue
        cs = sorted(runs[k])
        sm = [runs[k][c]['summary'] for c in cs]
        kw = dict(color=COLORS[k], linewidth=2, marker='o', markersize=5, label=NAMES[k], **styles.get(k, {}))
        ax_row[0].plot(cs, [x['output_tok_per_s'] for x in sm], **kw)
        ax_row[1].plot(cs, [x['tpot_ms']['p50'] for x in sm], **kw)
        ax_row[2].plot(cs, [x['ttft_ms']['p99'] / 1000 for x in sm], **kw)
    style(ax_row[0], 'Output throughput', 'concurrent clients', 'tokens / s')
    style(ax_row[1], 'Time per output token (median)', 'concurrent clients', 'ms')
    style(ax_row[2], 'Time to first token (p99)', 'concurrent clients', 's')
    for ax in ax_row:
        ax.set_xscale('log', base=2)
        ax.set_xticks([1, 4, 16, 32, 64])
        ax.set_xticklabels(['1', '4', '16', '32', '64'])
    ax_row[0].legend(frameon=False, fontsize=8)


def sweep_plots(runs, lines):
    os.makedirs(PLOTS, exist_ok=True)
    # 1. batching strategy, same model code
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    _lines(axes, runs, ['hf', 'static', 'continuous'], {})
    fig.suptitle('Batching strategy (first engine version, PyTorch attention)', x=0.01, ha='left', fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, 'batching.png'), dpi=150)
    plt.close(fig)
    # 2. against vLLM, like for like: repeated runs, mean with the range as error bars
    h2h = load_h2h()
    if h2h:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        for k in (FINAL['bf16'], 'vllm', FINAL['int8'], 'vllm_fp8'):
            if k not in h2h:
                continue
            series = dict(h2h[k])
            series.update(h2h.get(k + '_kvmatch', {}))   # where the KV cache fills, the runs with vLLM's cache size
            cs = sorted(series)
            kw = dict(color=COLORS[k], linewidth=2, marker='o', markersize=5, label=H2H_LABEL[k], capsize=3,
                      linestyle='--' if k in (FINAL['int8'], 'vllm_fp8') else '-')
            for ax, keys, scale in ((axes[0], ('output_tok_per_s',), 1), (axes[1], ('tpot_ms', 'p50'), 1),
                                    (axes[2], ('ttft_ms', 'p99'), 1000)):
                st = [mean_of(series[c], *keys) for c in cs]
                ax.errorbar(cs, [m / scale for m, _, _ in st],
                            yerr=[[(m - lo) / scale for m, lo, _ in st], [(hi - m) / scale for m, _, hi in st]], **kw)
        style(axes[0], 'Output throughput', 'concurrent clients', 'tokens / s')
        style(axes[1], 'Time per output token (median)', 'concurrent clients', 'ms')
        style(axes[2], 'Time to first token (p99)', 'concurrent clients', 's')
        for ax in axes:
            ax.set_xscale('log', base=2)
            ax.set_xticks([1, 4, 16, 32, 64])
            ax.set_xticklabels(['1', '4', '16', '32', '64'])
        axes[0].legend(frameon=False, fontsize=8)
        fig.suptitle('Engine against vLLM 0.34: prefix caching off, same KV-cache size at 32-64 clients (mean of 2 runs, bars: range)',
                     x=0.01, ha='left', fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(PLOTS, 'vs_vllm.png'), dpi=150)
        plt.close(fig)
    # 3. optimization steps at fixed load
    steps = [k for k in ('continuous', 'triton', 'graphs', 'graphs_int8') if k in runs]
    label = {'continuous': 'PyTorch attention', 'triton': '+ Triton paged attention', 'graphs': '+ CUDA graphs',
             'graphs_int8': '+ INT8 weights (Triton)', FINAL['int8']: '+ fused element-wise ops'}
    if FINAL['int8'] in h2h:
        steps.append(FINAL['int8'])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, c in zip(axes, (16, 32)):
        vals = [mean_of(h2h[k][c], 'output_tok_per_s')[0] if k == FINAL['int8'] else runs[k][c]['summary']['output_tok_per_s']
                for k in steps]
        ax.barh(range(len(vals)), vals, color=[COLORS[k] for k in steps], height=0.6)
        for i, v in enumerate(vals):
            ax.text(v + 8, i, f'{v:.0f}', va='center', fontsize=9, color='#333')
        top = max(vals)
        for key, ls, name in (('vllm', ':', 'vLLM bf16'), ('vllm_fp8', '--', 'vLLM FP8')):
            if key in h2h and c in h2h[key]:
                v = mean_of(h2h[key][c], 'output_tok_per_s')[0]
                ax.axvline(v, color=COLORS['vllm'], linewidth=1.2, linestyle=ls, label=f'{name}: {v:.0f}')
                top = max(top, v)
        ax.set_xlim(0, top * 1.1)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8)
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels([label[k] for k in steps])
        ax.invert_yaxis()
        style(ax, f'{c} concurrent clients', 'output tokens / s', '')
        ax.grid(axis='x', color='#e5e5e5', linewidth=0.8)
        ax.grid(axis='y', visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, 'optimization_steps.png'), dpi=150)
    plt.close(fig)

    lines += ['## Serving benchmark', '',
              'Trace: 256 requests built from FLORES-200 English text, prompts 64-1,024 tokens (mean 531), outputs '
              '32-384 tokens (mean 212), greedy decoding with ignore_eos so every server does the same work. '
              'Closed loop: each client sends its next request when the previous one finishes.', '',
              '![batching](plots/batching.png)', '', '![against vLLM](plots/vs_vllm.png)', '',
              '![optimization steps](plots/optimization_steps.png)', '',
              '| Server | Clients | Requests | Output tok/s | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | Preemptions |',
              '|---|---|---|---|---|---|---|']
    for k in [k for k in NAMES if k in runs]:
        for c in sorted(runs[k]):
            d = runs[k][c]
            sm = d['summary']
            st = d.get('server_stats') or {}
            lines.append(f'| {NAMES[k]} | {c} | {sm["ok"]}/{sm["requests"]} | {sm["output_tok_per_s"]:.0f} | '
                         f'{sm["ttft_ms"]["p50"]:.0f} / {sm["ttft_ms"]["p99"]:.0f} | '
                         f'{sm["tpot_ms"]["p50"]:.1f} / {sm["tpot_ms"]["p99"]:.1f} | {st.get("preemptions", "-")} |')
    lines.append('')


def tokenizer_plot(lines):
    f = os.path.join(RES, 'tokenizer_cost.json')
    if not os.path.exists(f):
        return
    res = json.load(open(f))
    names = list(res)
    first = names[0]
    order = sorted(LANGS, key=lambda c: res[first][c]['premium_vs_english'])
    fig, ax = plt.subplots(figsize=(9, 6.5))
    palette = ['#c2185b', '#e8a33d', '#1a73e8', '#5f6368']
    markers = ['o', 's', 'D', '^']
    for i, n in enumerate(names):
        ax.scatter([res[n][c]['premium_vs_english'] for c in order], range(len(order)), s=42 if i == 0 else 30,
                   color=palette[i % 4], marker=markers[i % 4], label=n, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([LANGS[c] for c in order])
    for t in ax.get_yticklabels():
        if t.get_text() == 'Armenian':
            t.set_fontweight('bold')
    ax.axvline(1, color='#999', linewidth=0.8)
    style(ax, 'Tokens for the same FLORES-200 sentence, relative to English', 'x English', '')
    ax.grid(axis='x', color='#e5e5e5', linewidth=0.8)
    ax.grid(axis='y', color='#f2f2f2', linewidth=0.6)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, 'tokenizer_premium.png'), dpi=150)
    plt.close(fig)
    lines += ['## Token premium by language', '', open(os.path.join(RES, 'tokenizer_cost.md')).read().split('\n', 2)[2],
              '![tokenizer premium](plots/tokenizer_premium.png)', '']


def quant_plot(lines):
    f = os.path.join(RES, 'quant_by_language.json')
    if not os.path.exists(f):
        return
    d = json.load(open(f))['bpc']
    base = d['bf16']
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, q, title in zip(axes, ('fake-int4-g128', 'fake-int3-g128'), ('4-bit weights (groups of 128)', '3-bit weights (groups of 128)')):
        inc = {c: 100 * (d[q][c] - base[c]) / base[c] for c in LANGS}
        order = sorted(LANGS, key=lambda c: inc[c])
        ax.barh(range(len(order)), [inc[c] for c in order], height=0.65,
                color=['#c2185b' if c == 'hye_Armn' else '#1a73e8' if c == 'eng_Latn' else '#b0b4ba' for c in order])
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([LANGS[c] for c in order])
        for i, c in enumerate(order):
            ax.text(inc[c] + max(inc.values()) * 0.01, i, f'+{inc[c]:.1f}%', va='center', fontsize=8, color='#333')
        style(ax, title, 'increase in bits per character over bf16 (%)', '')
        ax.grid(axis='x', color='#e5e5e5', linewidth=0.8)
        ax.grid(axis='y', visible=False)
    fig.suptitle('Quality lost to round-to-nearest weight quantization, by language (INT8: under 0.5% everywhere)',
                 x=0.01, ha='left', fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, 'quant_by_language.png'), dpi=150)
    plt.close(fig)
    lines += ['## Quantization damage by language', '', open(os.path.join(RES, 'quant_by_language.md')).read().split('\n', 2)[2],
              '![quantization by language](plots/quant_by_language.png)', '']


def lang_serving_plot(lines):
    f = os.path.join(RES, 'lang_serving.json')
    t = os.path.join(RES, 'tokenizer_cost.json')
    if not (os.path.exists(f) and os.path.exists(t)):
        return
    import math
    d = json.load(open(f))['per_language']
    tk = json.load(open(t))
    prem = tk[list(tk)[0]]
    eng = d['eng_Latn']['passages_per_s']
    codes = list(d)
    xs = [prem[c]['premium_vs_english'] for c in codes]
    ys = [eng / d[c]['passages_per_s'] for c in codes]
    lx, ly = [math.log(x) for x in xs[1:]], [math.log(y) for y in ys[1:]]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    slope = sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.scatter(xs, ys, s=34, color=['#c2185b' if c == 'hye_Armn' else '#5f6368' for c in codes], zorder=3)
    crowded = {'spa_Latn', 'deu_Latn', 'fra_Latn', 'heb_Hebr', 'tur_Latn', 'arb_Arab', 'kor_Hang', 'ukr_Cyrl'}
    for c, x, y in zip(codes, xs, ys):
        if c in crowded:          # unlabelled points between Japanese and Russian: see the table above
            continue
        ax.annotate(LANGS[c], (x, y), textcoords='offset points', xytext=(6, -10) if c == 'kat_Geor' else (5, -3), fontsize=8,
                    color='#c2185b' if c == 'hye_Armn' else '#333', fontweight='bold' if c == 'hye_Armn' else 'normal')
    grid = [1 + i * 0.05 for i in range(int((max(xs) * 1.05 - 1) / 0.05) + 1)]
    ax.plot(grid, [g ** slope for g in grid], color='#c2185b', linewidth=1, alpha=0.6, label=f'fit: time ~ premium^{slope:.2f}')
    ax.plot(grid, grid, color='#999', linewidth=0.8, linestyle='--', label='proportional')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ticks = [1, 2, 3, 4, 6, 8, 10]
    ax.set_xticks([t for t in ticks if t <= max(xs) * 1.1])
    ax.set_xticklabels([str(t) for t in ticks if t <= max(xs) * 1.1])
    ax.set_yticks([t for t in ticks if t <= max(ys) * 1.1])
    ax.set_yticklabels([str(t) for t in ticks if t <= max(ys) * 1.1])
    ax.minorticks_off()
    style(ax, 'Time to serve the same passage, relative to English', 'token premium (Qwen3 tokenizer, x English)',
          'time per passage (x English)')
    ax.grid(axis='x', color='#e5e5e5', linewidth=0.8)
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, 'lang_serving.png'), dpi=150)
    plt.close(fig)
    lines += ['## Serving cost by language, measured', '', open(os.path.join(RES, 'lang_serving.md')).read().split('\n', 2)[2],
              f'Log-log fit over the 19 non-English languages: time per passage grows as the token premium to the power {slope:.2f}.', '',
              '![serving cost by language](plots/lang_serving.png)', '']


def h2h_table(lines):
    runs = load_h2h()
    if not runs:
        return
    label, order = H2H_LABEL, H2H_ORDER
    levels = sorted({c for k in runs for c in runs[k]})
    lines += ['## Head-to-head, repeated', '', 'Final engine (Triton attention, CUDA graphs, fused element-wise ops, admission watermark) and vLLM, '
              'prefix caching off on both, alternating servers, each configuration run twice. '
              'Cells: mean output tokens/s (range over runs).', '',
              '| Server | ' + ' | '.join(f'{c} clients' for c in levels) + ' |', '|---|' + '---|' * len(levels)]
    for k in order:
        if k not in runs:
            continue
        cells = []
        for c in levels:
            xs = [x['output_tok_per_s'] for x in runs[k].get(c, [])]
            cells.append(f'{sum(xs) / len(xs):.0f} ({min(xs):.0f}-{max(xs):.0f})' if xs else '-')
        lines.append(f'| {label[k]} | ' + ' | '.join(cells) + ' |')
    lines += ['', 'Ratio of this engine to vLLM (mean):', '']
    for a, b, name in (('graphs_compile', 'vllm', 'bf16'), ('graphs_compile_kvmatch', 'vllm', 'bf16, same KV size'),
                       ('graphs_int8_compile', 'vllm_fp8', '8-bit weights'),
                       ('graphs_int8_compile_kvmatch', 'vllm_fp8', '8-bit weights, same KV size')):
        if a in runs and b in runs:
            parts = []
            for c in levels:
                xa = [x['output_tok_per_s'] for x in runs[a].get(c, [])]
                xb = [x['output_tok_per_s'] for x in runs[b].get(c, [])]
                if xa and xb:
                    parts.append(f'{c} clients {100 * (sum(xa) / len(xa)) / (sum(xb) / len(xb)):.0f}%')
            lines.append(f'- {name}: ' + ', '.join(parts))
    lines += ['', 'Latency, mean over runs: time to first token p50 / p99 (ms), time per output token p50 (ms).', '',
              '| Server | Clients | TTFT p50 / p99 | TPOT p50 |', '|---|---|---|---|']
    for k in order:
        for c in levels:
            if c in runs.get(k, {}):
                r = runs[k][c]
                lines.append(f'| {label[k]} | {c} | {mean_of(r, "ttft_ms", "p50")[0]:.0f} / {mean_of(r, "ttft_ms", "p99")[0]:.0f} | '
                             f'{mean_of(r, "tpot_ms", "p50")[0]:.1f} |')
    lines.append('')


def prefix_table(lines):
    files = sorted(glob.glob(os.path.join(RES, 'raw', 'prefix_*.json')))
    if not files:
        return
    names = {'graphs': 'this engine, bf16, no prefix caching', 'graphs_prefix': 'this engine, bf16, prefix caching',
             'graphs_int8': 'this engine, INT8, no prefix caching', 'graphs_int8_prefix': 'this engine, INT8, prefix caching',
             'vllm': 'vLLM 0.34, bf16 (prefix caching on by default)', 'vllm_fp8': 'vLLM 0.34, FP8 (prefix caching on by default)'}
    lines += ['## Prefix caching', '', 'Chat trace: 128 requests sharing an ~800-token system prompt, ~100-token question each, '
              '48-96 output tokens, 16 clients.', '',
              '| Server | Output tok/s | TTFT p50 / p99 (ms) | TPOT p50 (ms) |', '|---|---|---|---|']
    for key in names:
        f = os.path.join(RES, 'raw', f'prefix_{key}.json')
        if os.path.exists(f):
            sm = json.load(open(f))['summary']
            lines.append(f'| {names[key]} | {sm["output_tok_per_s"]:.0f} | {sm["ttft_ms"]["p50"]:.0f} / {sm["ttft_ms"]["p99"]:.0f} | '
                         f'{sm["tpot_ms"]["p50"]:.1f} |')
    lines.append('')


def main():
    os.makedirs(PLOTS, exist_ok=True)
    lines = ['# Results', '', 'Generated by `python -m bench.make_report` from the files in `results/`.', '']
    runs = load_sweep()
    if runs:
        sweep_plots(runs, lines)
    tokenizer_plot(lines)
    quant_plot(lines)
    h2h_table(lines)
    prefix_table(lines)
    lang_serving_plot(lines)
    open(os.path.join(RES, 'summary.md'), 'w').write('\n'.join(lines) + '\n')
    print('wrote results/summary.md and', ', '.join(sorted(os.listdir(PLOTS))))


if __name__ == '__main__':
    main()
