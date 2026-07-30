import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_ping():
    response = client.get('/')
    assert response.status_code == 200
    assert response.json()['result']['status'] == 'ok'


def test_ingest_unsupported_file(tmp_path: Path):
    file_path = tmp_path / 'test.docx'
    file_path.write_text('dummy')
    with open(file_path, 'rb') as f:
        response = client.post('/ingest', files={'file': ('test.docx', f, 'application/octet-stream')})
    assert response.status_code == 400
