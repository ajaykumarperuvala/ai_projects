import os
import time
from typing import Any, Dict


def make_response(result: Any, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
    return {
        'success': True,
        'result': result,
        'metadata': metadata or {},
        'timestamp': time.time(),
    }


def make_error(message: str, code: int = 400) -> Dict[str, Any]:
    return {
        'success': False,
        'error': {'message': message, 'code': code},
        'timestamp': time.time(),
    }


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path
