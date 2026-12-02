"""Starts each server configuration in turn, runs the load generator at several concurrency levels, stops it.

  python -m bench.run_sweep [config ...]      configs: hf, static, continuous, int8, vllm (default: all)

Results: results/raw/<config>_c<concurrency>.json, server logs in results/logs/.
"""
import json
import os
import subprocess
import sys
import time

import httpx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
VLLM = os.path.join(ROOT, '.venv-vllm', 'bin', 'vllm')
TRACE = os.path.join(ROOT, 'bench', 'traces', 'mixed.jsonl')

# concurrency -> number of requests (enough for the batch to reach a steady state)
LEVELS = {1: 12, 4: 32, 16: 96, 32: 128, 64: 192}

CONFIGS = {
    'hf': dict(cmd=[PY, '-B', '-m', 'baseline.hf_server', '--port', '8001'], port=8001, levels={1: 8, 4: 16}),
    'static': dict(cmd=[PY, '-B', '-m', 'engine.server', '--port', '8000', '--mode', 'static'], port=8000),
    'continuous': dict(cmd=[PY, '-B', '-m', 'engine.server', '--port', '8000'], port=8000),
    'int8': dict(cmd=[PY, '-B', '-m', 'engine.server', '--port', '8000', '--quant', 'int8'], port=8000),
    'triton': dict(cmd=[PY, '-B', '-m', 'engine.server', '--port', '8000', '--attn', 'triton'], port=8000),
    'triton_int8': dict(cmd=[PY, '-B', '-m', 'engine.server', '--port', '8000', '--attn', 'triton', '--quant', 'int8'],
                        port=8000),
    'graphs': dict(cmd=[PY, '-B', '-m', 'engine.server', '--port', '8000', '--attn', 'triton', '--cuda-graphs'], port=8000),
    'graphs_int8': dict(cmd=[PY, '-B', '-m', 'engine.server', '--port', '8000', '--attn', 'triton', '--cuda-graphs',
                             '--quant', 'int8'], port=8000),
}
# The engine with exactly vLLM's KV cache size (vLLM at 0.85 memory utilization reports 22,016 tokens in bf16 and 34,304
# with FP8 weights); one extra block is the CUDA-graph padding block.
CONFIGS['graphs_kvmatch'] = dict(cmd=CONFIGS['graphs']['cmd'] + ['--num-blocks', str(22016 // 16 + 1)], port=8000)
CONFIGS['graphs_int8_kvmatch'] = dict(cmd=CONFIGS['graphs_int8']['cmd'] + ['--num-blocks', str(34304 // 16 + 1)], port=8000)
CONFIGS['graphs_compile'] = dict(cmd=CONFIGS['graphs']['cmd'] + ['--compile'], port=8000)
CONFIGS['graphs_int8_compile'] = dict(cmd=CONFIGS['graphs_int8']['cmd'] + ['--compile'], port=8000)
CONFIGS['graphs_compile_kvmatch'] = dict(cmd=CONFIGS['graphs_kvmatch']['cmd'] + ['--compile'], port=8000)
CONFIGS['graphs_int8_compile_kvmatch'] = dict(cmd=CONFIGS['graphs_int8_kvmatch']['cmd'] + ['--compile'], port=8000)
VLLM_CMD = [VLLM, 'serve', 'Qwen/Qwen3-1.7B', '--port', '8002', '--dtype', 'bfloat16', '--gpu-memory-utilization', '0.85',
            '--max-model-len', '4096', '--max-num-seqs', '128', '--max-num-batched-tokens', '2048']
# Prefix caching off, as in the engine configurations above. vLLM turns it on by default, and the load levels reuse the
# first requests of the trace, so with it on vLLM skipped prefill for prompts it had seen at the previous level.
CONFIGS['vllm'] = dict(cmd=VLLM_CMD + ['--disable-prefix-caching'], port=8002)
# vLLM with 8-bit weights (FP8, quantized at load; this GPU supports FP8), the fair comparison for INT8 here.
CONFIGS['vllm_fp8'] = dict(cmd=VLLM_CMD + ['--disable-prefix-caching', '--quantization', 'fp8'], port=8002)


def wait_ready(port, proc, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            if httpx.get(f'http://127.0.0.1:{port}/health', timeout=2).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def run_config(name):
    cfg = CONFIGS[name]
    os.makedirs(os.path.join(ROOT, 'results', 'raw'), exist_ok=True)
    os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    env = dict(os.environ, HF_HUB_OFFLINE='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1', PYTHONUNBUFFERED='1')
    log = open(os.path.join(ROOT, 'results', 'logs', f'server_{name}.log'), 'w')
    proc = subprocess.Popen(cfg['cmd'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        if not wait_ready(cfg['port'], proc):
            print(f'{name}: server did not start (see results/logs/server_{name}.log)', flush=True)
            return
        print(f'{name}: server ready', flush=True)
        for conc, n in cfg.get('levels', LEVELS).items():
            out = os.path.join(ROOT, 'results', 'raw', f'{name}_c{conc}.json')
            r = subprocess.run([PY, '-B', '-m', 'bench.load_gen', '--url', f'http://127.0.0.1:{cfg["port"]}',
                                '--trace', TRACE, '--concurrency', str(conc), '--num-requests', str(n), '--out', out,
                                '--label', name], cwd=ROOT, env=env, capture_output=True, text=True)
            print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-500:], flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
        time.sleep(5)


def main():
    names = sys.argv[1:] or ['continuous', 'static', 'int8', 'hf', 'vllm']
    for n in names:
        run_config(n)
    print('sweep done', flush=True)


if __name__ == '__main__':
    main()
