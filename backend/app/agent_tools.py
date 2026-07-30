import json
import pandas as pd
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional


def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def load_sqlite_schema(path: str) -> Dict[str, List[str]]:
    import sqlite3
    conn = sqlite3.connect(path)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
    tables = [row[0] for row in cursor.fetchall()]
    schema = {}
    for table in tables:
        cursor.execute(f'SELECT * FROM "{table}" LIMIT 1')
        schema[table] = [desc[0] for desc in cursor.description]
    conn.close()
    return schema


def execute_sql(path: str, query: str) -> List[Dict[str, Any]]:
    conn = sqlite3.connect(path)
    cursor = conn.cursor()
    cursor.execute(query)
    rows = cursor.fetchall()
    columns = [desc[0] for desc in cursor.description]
    conn.close()
    return [dict(zip(columns, row)) for row in rows]


def generate_chart_data(df: pd.DataFrame, x_column: str, y_column: str) -> Dict[str, Any]:
    return {
        'x': df[x_column].tolist(),
        'y': df[y_column].tolist(),
        'type': 'line',
        'title': f'{y_column} by {x_column}',
    }


def render_chart_json(chart_data: Dict[str, Any]) -> str:
    return json.dumps(chart_data)
