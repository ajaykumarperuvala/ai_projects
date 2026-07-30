from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

from app.config import PROMETHEUS_ENABLED

REQUEST_LATENCY = Histogram('ai_app_request_seconds', 'Request latency in seconds', ['path'])
REQUEST_COUNTER = Counter('ai_app_requests_total', 'Total HTTP requests', ['path', 'method'])
ERROR_COUNTER = Counter('ai_app_errors_total', 'Total HTTP errors', ['path', 'status'])
LLM_PROMPT_COUNTER = Counter('ai_app_llm_prompts_total', 'LLM prompt requests', ['provider', 'model'])
LLM_PROMPT_ERROR_COUNTER = Counter('ai_app_llm_prompt_errors_total', 'LLM prompt errors', ['provider', 'model'])
HALLUCINATION_METRIC = Counter('ai_app_hallucination_checks_total', 'Hallucination validation requests', ['result'])


def record_request(path: str, method: str, latency: float):
    if not PROMETHEUS_ENABLED:
        return
    REQUEST_COUNTER.labels(path=path, method=method).inc()
    REQUEST_LATENCY.labels(path=path).observe(latency)


def record_error(path: str, status: int):
    if not PROMETHEUS_ENABLED:
        return
    ERROR_COUNTER.labels(path=path, status=str(status)).inc()


def record_prompt(provider: str, model: str):
    if not PROMETHEUS_ENABLED:
        return
    LLM_PROMPT_COUNTER.labels(provider=provider, model=model).inc()


def record_prompt_error(provider: str, model: str):
    if not PROMETHEUS_ENABLED:
        return
    LLM_PROMPT_ERROR_COUNTER.labels(provider=provider, model=model).inc()


def record_hallucination_result(valid: bool):
    if not PROMETHEUS_ENABLED:
        return
    HALLUCINATION_METRIC.labels(result='valid' if valid else 'problematic').inc()


def generate_metrics() -> bytes:
    return generate_latest()


def metrics_content_type() -> str:
    return CONTENT_TYPE_LATEST
