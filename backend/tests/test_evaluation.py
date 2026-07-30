from fastapi.testclient import TestClient

from app.evaluation import detect_hallucination, validate_json_response
from app.main import app

client = TestClient(app)


def test_metrics_endpoint_returns_plain_text():
    response = client.get('/metrics')
    assert response.status_code == 200
    assert 'help' in response.text.lower() or response.text


def test_validate_json_response_valid():
    response = validate_json_response(
        {
            'summary': 'ok',
            'insights': [],
            'actions': [],
            'raw_code': '',
            'error': None,
        },
        ['summary', 'insights', 'actions', 'raw_code', 'error'],
    )
    assert response['valid'] is True
    assert response['missing_keys'] == []


def test_validate_json_response_invalid():
    response = validate_json_response({'summary': 'ok'}, ['summary', 'insights', 'actions', 'raw_code', 'error'])
    assert response['valid'] is False
    assert 'insights' in response['missing_keys']


def test_detect_hallucination_flags_uncertain_language():
    result = detect_hallucination('I think this is correct.', [{'source': 'test'}])
    assert result['valid'] is False
    assert 'uncertain_language' in result['issues']
