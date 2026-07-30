import json
import time
from pathlib import Path
from typing import Callable

from fastapi import Request

from app.metrics import record_request, record_error

LOG_PATH = Path(__file__).resolve().parent / '..' / 'data' / 'prompt_logs.json'
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


async def request_timing_middleware(request: Request, call_next: Callable):
    start = time.time()
    response = await call_next(request)
    latency = time.time() - start
    record_request(request.url.path, request.method, latency)
    if response.status_code >= 400:
        record_error(request.url.path, response.status_code)

    if request.url.path in ('/query', '/analyze_csv', '/analyze_sqlite'):
        entry = {
            'path': request.url.path,
            'method': request.method,
            'query': request.url.query,
            'latency': latency,
            'status_code': response.status_code,
            'timestamp': start,
        }
        try:
            existing = []
            if LOG_PATH.exists():
                existing = json.loads(LOG_PATH.read_text(encoding='utf-8'))
            existing.append(entry)
            LOG_PATH.write_text(json.dumps(existing, indent=2), encoding='utf-8')
        except Exception:
            pass
    return response


def track_prompt(prompt: str, metadata: dict):
    entry = {'prompt': prompt, 'metadata': metadata, 'timestamp': time.time()}
    try:
        existing = []
        if LOG_PATH.exists():
            existing = json.loads(LOG_PATH.read_text(encoding='utf-8'))
        existing.append(entry)
        LOG_PATH.write_text(json.dumps(existing, indent=2), encoding='utf-8')
    except Exception:
        pass


def track_prompt_usage(provider: str, metadata: dict):
    entry = {'provider': provider, 'usage': metadata, 'timestamp': time.time()}
    try:
        existing = []
        if LOG_PATH.exists():
            existing = json.loads(LOG_PATH.read_text(encoding='utf-8'))
        existing.append(entry)
        LOG_PATH.write_text(json.dumps(existing, indent=2), encoding='utf-8')
    except Exception:
        pass
