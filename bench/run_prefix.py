"""Prefix caching benefit on a chat trace where every request shares an ~800-token system prompt.

  python -m bench.run_prefix

Runs each configuration at 16 concurrent clients on bench/traces/sysprompt.jsonl and writes
results/raw/prefix_<config>.json.
"""
import os
import subprocess
import sys

from bench.run_sweep import CONFIGS, PY, ROOT, VLLM_CMD, wait_ready

CONFIGS = dict(CONFIGS)
# Here prefix caching is the point, so vLLM runs with its default (on).
CONFIGS['vllm'] = dict(cmd=VLLM_CMD, port=8002)
CONFIGS['vllm_fp8'] = dict(cmd=VLLM_CMD + ['--quantization', 'fp8'], port=8002)
CONFIGS['graphs_int8_prefix'] = dict(cmd=CONFIGS['graphs_int8']['cmd'] + ['--prefix-caching'], port=8000)
CONFIGS['graphs_prefix'] = dict(cmd=CONFIGS['graphs']['cmd'] + ['--prefix-caching'], port=8000)
TRACE = os.path.join(ROOT, 'bench', 'traces', 'sysprompt.jsonl')


def main():
    names = sys.argv[1:] or ['graphs_int8', 'graphs_int8_prefix', 'vllm']
    env = dict(os.environ, HF_HUB_OFFLINE='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1', PYTHONUNBUFFERED='1')
    for name in names:
        cfg = CONFIGS[name]
        log = open(os.path.join(ROOT, 'results', 'logs', f'server_prefix_{name}.log'), 'w')
        proc = subprocess.Popen(cfg['cmd'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            if not wait_ready(cfg['port'], proc):
                print(f'{name}: server did not start', flush=True)
                continue
            out = os.path.join(ROOT, 'results', 'raw', f'prefix_{name}.json')
            r = subprocess.run([PY, '-B', '-m', 'bench.load_gen', '--url', f'http://127.0.0.1:{cfg["port"]}', '--trace',
                                TRACE, '--concurrency', '16', '--out', out, '--label', name], cwd=ROOT, env=env,
                               capture_output=True, text=True)
            print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-500:], flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
    print('prefix runs done', flush=True)


if __name__ == '__main__':
    main()
