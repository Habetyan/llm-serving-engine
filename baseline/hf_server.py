"""Week-1 baseline: transformers generate(), one request at a time, same streaming API as the engine.

  python -m baseline.hf_server --port 8001

Requests queue behind a lock: this is what serving looks like with no batching at all.
"""
import argparse
import asyncio
import json
import threading
import time
import uuid

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from engine.paths import MODEL_PATH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8001)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16).cuda().eval()
    lock = asyncio.Lock()
    app = FastAPI()

    @app.get('/health')
    async def health():
        return {'ok': True}

    @app.post('/v1/completions')
    async def completions(req: Request):
        body = await req.json()
        ids = tok(body['prompt'], return_tensors='pt').input_ids.cuda()
        max_tokens = int(body.get('max_tokens', 256))
        include_usage = bool((body.get('stream_options') or {}).get('include_usage'))
        rid, created = 'cmpl-' + uuid.uuid4().hex[:24], int(time.time())

        async def sse():
            async with lock:
                streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
                kw = dict(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_tokens,
                          do_sample=False, streamer=streamer)
                if body.get('ignore_eos'):
                    kw['min_new_tokens'] = max_tokens
                th = threading.Thread(target=lambda: model.generate(**kw))
                th.start()
                loop = asyncio.get_running_loop()
                it = iter(streamer)
                while True:
                    text = await loop.run_in_executor(None, next, it, None)
                    if text is None:
                        break
                    if text:
                        yield 'data: ' + json.dumps({'id': rid, 'object': 'text_completion', 'created': created,
                                                     'choices': [{'index': 0, 'text': text, 'finish_reason': None}]}) + '\n\n'
                th.join()
            if include_usage:
                yield 'data: ' + json.dumps({'id': rid, 'choices': [], 'usage': {
                    'prompt_tokens': ids.shape[1], 'completion_tokens': max_tokens}}) + '\n\n'
            yield 'data: [DONE]\n\n'
        return StreamingResponse(sse(), media_type='text/event-stream')

    print('baseline ready', flush=True)
    uvicorn.run(app, host='127.0.0.1', port=a.port, log_level='warning')


if __name__ == '__main__':
    main()
