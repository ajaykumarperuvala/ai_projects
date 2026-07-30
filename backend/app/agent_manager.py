import json
import re
import sqlite3
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.llm_client import call_openai_chat
from app.prompt_tracker import track_prompt


JSON_KEYS = {'summary', 'insights', 'actions', 'raw_code', 'error'}
SQL_KEYS = {'summary', 'query', 'result', 'error'}


def _extract_json(content: str) -> Optional[Dict[str, Any]]:
    json_text = content.strip()
    try:
        return json.loads(json_text)
    except json.JSONDecodeError:
        match = re.search(r'\{.*\}', content, re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None


def _safe_execution_environment() -> Dict[str, Any]:
    builtins = {
        'abs': abs,
        'all': all,
        'any': any,
        'bool': bool,
        'dict': dict,
        'enumerate': enumerate,
        'float': float,
        'int': int,
        'len': len,
        'list': list,
        'max': max,
        'min': min,
        'pow': pow,
        'print': print,
        'range': range,
        'round': round,
        'str': str,
        'sum': sum,
        'zip': zip,
    }
    return {'__builtins__': builtins, 'pd': pd, 'np': np}


def _review_analysis(analysis: Dict[str, Any], request: str) -> Dict[str, Any]:
    if not isinstance(analysis, dict):
        return {'valid': False, 'message': 'Analysis output is not a JSON object.'}
    missing = JSON_KEYS - set(analysis.keys())
    if missing:
        return {'valid': False, 'message': f'Missing keys: {sorted(missing)}.'}
    if analysis.get('error'):
        return {'valid': False, 'message': f'Analysis contains an error: {analysis.get("error")}'}
    return {'valid': True, 'message': 'Analysis structure looks correct.'}


def _execute_python_code(code: str, env: Dict[str, Any]) -> Dict[str, Any]:
    execution_environment = _safe_execution_environment()
    execution_environment.update(env)
    try:
        exec(code, execution_environment)
    except Exception as exc:
        return {'analysis': None, 'error': str(exc), 'traceback': str(exc)}

    analysis = execution_environment.get('analysis_response') or execution_environment.get('result')
    if isinstance(analysis, dict):
        return {'analysis': analysis, 'error': None}
    if analysis is None:
        return {'analysis': None, 'error': 'Python execution completed but no analysis_response or result was defined.'}
    return {'analysis': {'result': analysis, 'summary': '', 'insights': [], 'actions': [], 'raw_code': code, 'error': None}, 'error': None}


def _build_csv_prompt(df: pd.DataFrame, question: str) -> str:
    schema = [{'column': col, 'dtype': str(dtype)} for col, dtype in df.dtypes.items()]
    return (
        'You are a data analysis assistant. Use the provided pandas DataFrame named df to answer the business question. '\
        'Produce a JSON object with keys: summary, insights, actions, raw_code, error. '\
        'The raw_code field should be Python code that uses df to compute the answer and assign an analysis_response dictionary. '\
        'Do not include any explanation outside the JSON object. '\
        f'Data columns: {json.dumps(schema, indent=2)}\nQuestion: {question}\n'\
        'If no code is needed, raw_code can be an empty string, but still return the required keys.'
    )


def analyze_csv(path: str, question: str) -> Dict[str, Any]:
    df = pd.read_csv(path)
    prompt = _build_csv_prompt(df, question)
    track_prompt(prompt, {'tool': 'csv_analysis', 'path': path})

    analysis: Dict[str, Any] = {
        'summary': {
            'rows': int(df.shape[0]),
            'columns': df.columns.tolist(),
            'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
        },
        'insights': [],
        'actions': [],
        'raw_code': '',
        'error': None,
    }

    try:
        llm_output = call_openai_chat([
            {'role': 'system', 'content': 'You are a meticulous data analyst who returns strict JSON.'},
            {'role': 'user', 'content': prompt},
        ])
        parsed = _extract_json(llm_output) or {}
        raw_code = parsed.get('raw_code', '')
        if raw_code:
            execution = _execute_python_code(raw_code, {'df': df})
            if execution['error']:
                analysis = {'summary': analysis['summary'], 'insights': ['LLM code execution failed.'], 'actions': ['Review or regenerate the python code.'], 'raw_code': raw_code, 'error': execution['error']}
            else:
                analysis = execution['analysis']
                analysis.setdefault('raw_code', raw_code)
        else:
            analysis = {**analysis, **{k: parsed.get(k, analysis[k]) for k in analysis}}
    except Exception as exc:
        analysis = {'summary': analysis['summary'], 'insights': ['Falling back to deterministic analysis due to LLM failure.'], 'actions': ['Use the uploaded file to compute metrics locally.'], 'raw_code': '', 'error': str(exc)}

    review = _review_analysis(analysis, question)
    if not review['valid']:
        analysis['insights'].append(review['message'])
        if analysis['error'] is None:
            analysis['error'] = review['message']

    return {'analysis': analysis}


def _build_sqlite_prompt(schema: Dict[str, List[str]], question: str) -> str:
    return (
        'You are a SQL analyst. Given the table schema below, write a valid SELECT SQL query and return JSON with keys: summary, query, result, error. '\
        'Only use SELECT queries. Do not include any explanation outside the JSON object. '\
        f'Table schema: {json.dumps(schema, indent=2)}\nQuestion: {question}'
    )


def analyze_sqlite(path: str, question: str) -> Dict[str, Any]:
    conn = sqlite3.connect(path)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
    tables = [row[0] for row in cursor.fetchall()]

    schema = {}
    for table in tables:
        cursor.execute(f'SELECT * FROM "{table}" LIMIT 1')
        columns = [desc[0] for desc in cursor.description]
        schema[table] = columns

    prompt = _build_sqlite_prompt(schema, question)
    track_prompt(prompt, {'tool': 'sqlite_analysis', 'path': path})

    analysis: Dict[str, Any] = {
        'summary': {'tables': tables, 'schema': schema},
        'query': '',
        'result': 'No query produced.',
        'error': None,
    }

    try:
        llm_output = call_openai_chat([
            {'role': 'system', 'content': 'You are a careful SQL analyst who returns strict JSON.'},
            {'role': 'user', 'content': prompt},
        ])
        parsed = _extract_json(llm_output) or {}
        sql = parsed.get('query', '').strip()
        if sql and sql.lower().startswith('select'):
            try:
                cursor.execute(sql)
                rows = cursor.fetchall()
                columns = [desc[0] for desc in cursor.description]
                analysis = {
                    'summary': parsed.get('summary', analysis['summary']),
                    'query': sql,
                    'result': [dict(zip(columns, row)) for row in rows],
                    'error': None,
                }
            except Exception as exc:
                analysis = {'summary': analysis['summary'], 'query': sql, 'result': [], 'error': str(exc)}
        else:
            analysis = {**analysis, **parsed, 'error': parsed.get('error', 'No valid SELECT query returned.')}
    except Exception as exc:
        analysis = {'summary': analysis['summary'], 'query': '', 'result': [], 'error': str(exc)}

    conn.close()
    if analysis.get('error') is None and not analysis.get('query'):
        analysis['error'] = 'No SQL query was generated.'

    return {'analysis': analysis}
