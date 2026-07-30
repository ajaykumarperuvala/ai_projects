import json

from app.metrics import record_hallucination_result


def validate_json_response(response: dict, required_keys: list) -> dict:
    missing = [key for key in required_keys if key not in response]
    valid = not missing
    record_hallucination_result(valid)
    return {
        'valid': valid,
        'missing_keys': missing,
        'response': response,
    }


def detect_hallucination(answer: str, references: list) -> dict:
    issues = []
    normalized_answer = answer.lower()
    if 'as far as i know' in normalized_answer or 'i think' in normalized_answer:
        issues.append('uncertain_language')
    if not references:
        issues.append('no_references')
    valid = not issues
    record_hallucination_result(valid)
    return {'valid': valid, 'issues': issues, 'answer': answer}


def load_evaluation_examples(path: str) -> list:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)
