import json
import requests
from functools import lru_cache
from typing import Dict, Any, List

import openai

from app.config import OPENAI_API_KEY, USE_OPENAI, MODEL_PROVIDER, HF_MODEL_NAME, OLLAMA_URL
from app.metrics import record_prompt, record_prompt_error
from app.prompt_tracker import track_prompt, track_prompt_usage

DEFAULT_MODEL = 'gpt-4o-mini'
EMBEDDING_MODEL = 'text-embedding-3-small'


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _estimate_cost(provider: str, model_name: str, tokens: int) -> float:
    if provider == 'openai':
        return round(tokens * 0.0003 / 1000, 6)
    return 0.0


def _build_openai_client() -> openai.OpenAI:
    if not USE_OPENAI:
        raise ValueError('OpenAI is not enabled. Set USE_OPENAI=true to use OpenAI provider.')
    if not OPENAI_API_KEY:
        raise ValueError('OpenAI API key is required.')
    return openai.OpenAI(api_key=OPENAI_API_KEY)


def _messages_to_prompt(messages: List[Dict[str, Any]]) -> str:
    prompt_lines = []
    for message in messages:
        role = message.get('role', 'user').upper()
        content = message.get('content', '')
        prompt_lines.append(f'{role}: {content}')
    return '\n\n'.join(prompt_lines)


def _call_openai_chat(messages: List[Dict[str, Any]], model_name: str = DEFAULT_MODEL) -> str:
    client = _build_openai_client()
    try:
        response = client.chat.completions.create(model=model_name, messages=messages, temperature=0.0)
    except AttributeError:
        response = openai.ChatCompletion.create(model=model_name, messages=messages, temperature=0.0)
    message = response.choices[0].message
    return message.get('content', '') if isinstance(message, dict) else message.content


def _call_hf_chat(messages: List[Dict[str, Any]], model_name: str = HF_MODEL_NAME) -> str:
    from transformers import pipeline

    prompt_text = _messages_to_prompt(messages)
    generator = _get_hf_generator()
    outputs = generator(prompt_text, max_new_tokens=512, do_sample=False)
    if outputs and isinstance(outputs, list):
        return outputs[0].get('generated_text', '')
    return ''


def _get_hf_generator():
    from transformers import pipeline

    return pipeline('text-generation', model=HF_MODEL_NAME, return_full_text=False)


def _call_ollama_chat(messages: List[Dict[str, Any]], model_name: str = HF_MODEL_NAME) -> str:
    prompt_text = _messages_to_prompt(messages)
    payload = {'model': model_name, 'messages': messages, 'temperature': 0.0}
    response = requests.post(f'{OLLAMA_URL}/v1/chat/completions', json=payload, timeout=60)
    response.raise_for_status()
    data = response.json()
    if 'choices' in data and data['choices']:
        return data['choices'][0].get('message', {}).get('content', '')
    return data.get('output', '') if isinstance(data.get('output'), str) else ''


def call_llm(messages: List[Dict[str, Any]], model_name: str = DEFAULT_MODEL) -> str:
    provider = MODEL_PROVIDER
    prompt_text = _messages_to_prompt(messages)
    track_prompt(prompt_text, {'provider': provider, 'model': model_name})

    try:
        if provider == 'huggingface':
            content = _call_hf_chat(messages, model_name=model_name)
        elif provider == 'ollama':
            content = _call_ollama_chat(messages, model_name=model_name)
        else:
            content = _call_openai_chat(messages, model_name=model_name)
        token_count = _estimate_tokens(prompt_text + content)
        cost = _estimate_cost(provider, model_name, token_count)
        track_prompt_usage(provider, {'model': model_name, 'tokens': token_count, 'estimated_cost': cost})
        record_prompt(provider, model_name)
        return content
    except Exception as exc:
        record_prompt_error(provider, model_name)
        raise


def answer_with_context(question: str, context: str, citations: str) -> Dict[str, Any]:
    prompt_text = (
        'You are an AI assistant that answers user questions using the provided context and citations. '
        'Include references to source text in your answer.\n\n'
        f'Context:\n{context}\n\nCitations:\n{citations}\n\nQuestion: {question}'
    )
    messages = [
        {'role': 'system', 'content': 'You are an AI assistant that answers user questions using the provided context and citations. Include references to source text in your answer.'},
        {'role': 'user', 'content': prompt_text},
    ]
    answer_text = call_llm(messages)
    return {'text': answer_text, 'model': f'{MODEL_PROVIDER}:{model_name if (model_name := DEFAULT_MODEL) else DEFAULT_MODEL}'}


def call_openai_chat(messages: List[Dict[str, Any]], model_name: str = DEFAULT_MODEL) -> str:
    return call_llm(messages, model_name=model_name)


@lru_cache(maxsize=1)
def _get_hf_generator():
    return pipeline('text-generation', model=HF_MODEL_NAME, return_full_text=False)
