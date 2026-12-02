"""Starts the engine (Triton attention, CUDA graphs, INT8 weights) and runs the per-language serving study against it.

  python -m bench.run_lang [config]
"""
import os
import subprocess
import sys

from bench.run_sweep import CONFIGS, PY, ROOT, wait_ready


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'graphs_int8'
    cfg = CONFIGS[name]
    env = dict(os.environ, HF_HUB_OFFLINE='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1', PYTHONUNBUFFERED='1')
    log = open(os.path.join(ROOT, 'results', 'logs', f'server_lang_{name}.log'), 'w')
    proc = subprocess.Popen(cfg['cmd'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        if not wait_ready(cfg['port'], proc):
            print('server did not start', flush=True)
            return
        subprocess.run([PY, '-B', '-m', 'study.lang_serving', '--url', f'http://127.0.0.1:{cfg["port"]}'], cwd=ROOT, env=env)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == '__main__':
    main()
