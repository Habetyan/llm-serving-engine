"""Final comparison, repeated: the finished engine against vLLM, alternating servers so drift (temperature, clocks)
affects both alike.

  python -m bench.run_headtohead [repeats] [config,config,...] [clients,clients,...]

Results: results/raw/h2h_<config>_r<repeat>_c<clients>.json
"""
import os
import subprocess
import sys

from bench.run_sweep import CONFIGS, PY, ROOT, TRACE, wait_ready

LEVELS = {1: 12, 4: 32, 16: 96, 32: 128, 64: 192}
PAIRS = ['graphs', 'vllm', 'graphs_int8', 'vllm_fp8']


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    pairs = sys.argv[2].split(',') if len(sys.argv) > 2 else PAIRS
    levels = {int(c): LEVELS[int(c)] for c in sys.argv[3].split(',')} if len(sys.argv) > 3 else LEVELS
    env = dict(os.environ, HF_HUB_OFFLINE='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1', PYTHONUNBUFFERED='1')
    for r in range(1, reps + 1):
        for name in pairs:
            cfg = CONFIGS[name]
            log = open(os.path.join(ROOT, 'results', 'logs', f'server_h2h_{name}_r{r}.log'), 'w')
            proc = subprocess.Popen(cfg['cmd'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                if not wait_ready(cfg['port'], proc):
                    print(f'{name} r{r}: server did not start', flush=True)
                    continue
                for c, n in levels.items():
                    out = os.path.join(ROOT, 'results', 'raw', f'h2h_{name}_r{r}_c{c}.json')
                    res = subprocess.run([PY, '-B', '-m', 'bench.load_gen', '--url', f'http://127.0.0.1:{cfg["port"]}',
                                          '--trace', TRACE, '--concurrency', str(c), '--num-requests', str(n), '--out', out,
                                          '--label', f'{name}_r{r}'], cwd=ROOT, env=env, capture_output=True, text=True)
                    print(res.stdout.strip().splitlines()[-1] if res.stdout.strip() else res.stderr[-300:], flush=True)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                subprocess.run(['sleep', '8'])
    print('head-to-head done', flush=True)


if __name__ == '__main__':
    main()
