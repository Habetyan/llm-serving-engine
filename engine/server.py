"""OpenAI-compatible HTTP server around the engine.

  python -m engine.server --port 8000 [--mode static] [--quant int8] [--prefix-caching]

Endpoints: POST /v1/completions, POST /v1/chat/completions (both with "stream": true/false), GET /health,
GET /stats. Accepts "ignore_eos" like vLLM, so the same benchmark runs against both.

The engine runs in its own thread and steps whenever it has work; each request waits on an asyncio queue that the
engine thread feeds after every step.
"""
import argparse
import asyncio
import json
import queue
import threading
import time
import traceback
import uuid

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .engine import Engine, SamplingParams
from .paths import MODEL_PATH


class AsyncEngine:
    def __init__(self, engine):
        self.engine = engine
        self.inbox = queue.Queue()
        self.streams = {}
        self.loop = None

    def start(self, loop):
        self.loop = loop
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, prompt_ids, params):
        q = asyncio.Queue()
        self.inbox.put((prompt_ids, params, q))
        return q

    def _push(self, q, item):
        self.loop.call_soon_threadsafe(q.put_nowait, item)

    def _admit(self, item):
        prompt_ids, params, q = item
        try:
            seq = self.engine.add(prompt_ids, params)
            self.streams[seq.id] = q
        except Exception as e:  # request too long etc.
            self._push(q, ('error', str(e)))

    def _run(self):
        eng = self.engine
        while True:
            if not eng.has_work():
                self._admit(self.inbox.get())
            while True:
                try:
                    self._admit(self.inbox.get_nowait())
                except queue.Empty:
                    break
            try:
                t0 = time.perf_counter()
                outs = eng.step()
                eng.stats['step_wall'] = eng.stats.get('step_wall', 0.0) + time.perf_counter() - t0
                eng.stats['running_sum'] = eng.stats.get('running_sum', 0) + len(eng.running)
            except Exception:
                err = traceback.format_exc()
                print(err, flush=True)
                for q in self.streams.values():
                    self._push(q, ('error', 'engine failure'))
                self.streams.clear()
                eng.waiting.clear()
                eng.running.clear()
                continue
            t1 = time.perf_counter()
            for o in outs:
                q = self.streams.get(o.seq.id)
                if q is None:
                    continue
                self._push(q, ('token', o.token, o.finished, o.seq.finish_reason, len(o.seq.prompt_ids)))
                if o.finished:
                    del self.streams[o.seq.id]
            eng.stats['push_time'] = eng.stats.get('push_time', 0.0) + time.perf_counter() - t1


def build_app(engine, tokenizer, model_name):
    app = FastAPI()
    aeng = AsyncEngine(engine)

    @app.on_event('startup')
    async def _start():
        aeng.start(asyncio.get_running_loop())

    @app.get('/health')
    async def health():
        return {'ok': True}

    @app.get('/stats')
    async def stats():
        return {**engine.info(), **engine.stats, 'prefix_hits': engine.bm.hits, 'prefix_lookups': engine.bm.lookups}

    @app.get('/v1/models')
    async def models():
        return {'object': 'list', 'data': [{'id': model_name, 'object': 'model'}]}

    def params_from(body):
        return SamplingParams(max_tokens=int(body.get('max_tokens') or 256),
                              temperature=float(body.get('temperature', 0.0) or 0.0),
                              top_p=float(body.get('top_p', 1.0) or 1.0), top_k=int(body.get('top_k', 0) or 0),
                              ignore_eos=bool(body.get('ignore_eos', False)))

    async def run(prompt_ids, body, chat):
        params = params_from(body)
        q = aeng.submit(prompt_ids, params)
        rid = ('chatcmpl-' if chat else 'cmpl-') + uuid.uuid4().hex[:24]
        created = int(time.time())
        obj = 'chat.completion' if chat else 'text_completion'

        def chunk(text, finish=None):
            if chat:
                choice = {'index': 0, 'delta': {'content': text} if text else {}, 'finish_reason': finish}
            else:
                choice = {'index': 0, 'text': text, 'finish_reason': finish}
            return {'id': rid, 'object': obj + ('.chunk' if chat else ''), 'created': created, 'model': model_name,
                    'choices': [choice]}

        async def tokens():
            ids, sent = [], ''
            while True:
                item = await q.get()
                if item[0] == 'error':
                    raise RuntimeError(item[1])
                _, tok, finished, reason, n_prompt = item
                ids.append(tok)
                text = tokenizer.decode(ids, skip_special_tokens=True)
                delta = ''
                if not text.endswith('�'):          # wait for the rest of a multi-byte character
                    delta, sent = text[len(sent):], text
                yield delta, finished, reason, len(ids), n_prompt
                if finished:
                    return

        if body.get('stream'):
            include_usage = bool((body.get('stream_options') or {}).get('include_usage'))

            async def sse():
                try:
                    async for delta, finished, reason, n_out, n_prompt in tokens():
                        if delta or finished:
                            yield 'data: ' + json.dumps(chunk(delta, reason if finished else None)) + '\n\n'
                        if finished and include_usage:
                            u = {'id': rid, 'object': obj, 'created': created, 'model': model_name, 'choices': [],
                                 'usage': {'prompt_tokens': n_prompt, 'completion_tokens': n_out,
                                           'total_tokens': n_prompt + n_out}}
                            yield 'data: ' + json.dumps(u) + '\n\n'
                except RuntimeError as e:
                    yield 'data: ' + json.dumps({'error': {'message': str(e)}}) + '\n\n'
                yield 'data: [DONE]\n\n'
            return StreamingResponse(sse(), media_type='text/event-stream')

        text, reason, n_out, n_prompt = '', None, 0, len(prompt_ids)
        try:
            async for delta, finished, reason, n_out, n_prompt in tokens():
                text += delta
        except RuntimeError as e:
            return JSONResponse({'error': {'message': str(e)}}, status_code=400)
        choice = ({'index': 0, 'message': {'role': 'assistant', 'content': text}, 'finish_reason': reason} if chat
                  else {'index': 0, 'text': text, 'finish_reason': reason})
        return {'id': rid, 'object': obj, 'created': created, 'model': model_name, 'choices': [choice],
                'usage': {'prompt_tokens': n_prompt, 'completion_tokens': n_out, 'total_tokens': n_prompt + n_out}}

    @app.post('/v1/completions')
    async def completions(req: Request):
        body = await req.json()
        prompt = body.get('prompt', '')
        ids = prompt if isinstance(prompt, list) else tokenizer(prompt)['input_ids']
        return await run(ids, body, chat=False)

    @app.post('/v1/chat/completions')
    async def chat(req: Request):
        body = await req.json()
        text = tokenizer.apply_chat_template(body['messages'], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=bool(body.get('enable_thinking', False)))
        return await run(tokenizer(text)['input_ids'], body, chat=True)

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--mode', default='continuous', choices=['continuous', 'static'])
    ap.add_argument('--quant', default=None)
    ap.add_argument('--prefix-caching', action='store_true')
    ap.add_argument('--max-num-seqs', type=int, default=128)
    ap.add_argument('--max-batched-tokens', type=int, default=2048)
    ap.add_argument('--block-size', type=int, default=16)
    ap.add_argument('--max-model-len', type=int, default=4096)
    ap.add_argument('--num-blocks', type=int, default=None)
    ap.add_argument('--attn', default='torch', choices=['torch', 'triton'])
    ap.add_argument('--cuda-graphs', action='store_true')
    ap.add_argument('--prefill-attn', default='loop', choices=['loop', 'varlen'])
    ap.add_argument('--watermark', type=int, default=1, help='free blocks kept per running sequence (0 = none)')
    ap.add_argument('--compile', action='store_true', help='fuse element-wise operations with torch.compile')
    ap.add_argument('--model-name', default='Qwen/Qwen3-1.7B')
    a = ap.parse_args()
    if a.compile:
        from . import model
        model.set_compile(True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    eng = Engine(quant=a.quant, mode=a.mode, prefix_caching=a.prefix_caching, max_num_seqs=a.max_num_seqs,
                 max_batched_tokens=a.max_batched_tokens, block_size=a.block_size, max_model_len=a.max_model_len,
                 num_blocks=a.num_blocks, attn=a.attn, cuda_graphs=a.cuda_graphs, prefill_attn=a.prefill_attn,
                 watermark=a.watermark)
    # Warm up: Triton compiles and autotunes per batch-size bucket on first use; do that here, not during
    # the first real requests. Prompt lengths and batch sizes cover every bucket of the INT8 matmul.
    for n_tokens in (8, 24, 48, 100, 600):
        eng.generate([[1000 + i for i in range(n_tokens)]], SamplingParams(max_tokens=2, ignore_eos=True))
    for batch in (4, 24, 48, 100):
        eng.generate([[1000, 1001, 1002]] * batch, SamplingParams(max_tokens=3, ignore_eos=True))
    eng.stats = {k: 0 for k in eng.stats}
    print('engine ready', eng.info(), flush=True)
    uvicorn.run(build_app(eng, tok, a.model_name), host='127.0.0.1', port=a.port, log_level='warning')


if __name__ == '__main__':
    main()
