
from __future__ import annotations

import math
import os
from contextlib import contextmanager

import pandas as pd
import psycopg2
from dotenv import load_dotenv
from psycopg2.extras import Json

from .metrics import MethodResult

load_dotenv()


def _config() -> dict:
    """Зчитати параметри підключення з оточення (.env)."""
    return {
        "host": os.getenv("DB_HOST", "localhost"),
        "port": os.getenv("DB_PORT", "5432"),
        "dbname": os.getenv("DB_NAME", "dim_reduction"),
        "user": os.getenv("DB_USER", "postgres"),
        "password": os.getenv("DB_PASSWORD", ""),
        "connect_timeout": 3,
    }


@contextmanager
def get_connection():
    conn = psycopg2.connect(**_config())
    try:
        yield conn
    finally:
        conn.close()


def test_connection() -> tuple[bool, str]:
    try:
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1")
        return True, "Підключення до бази даних успішне."
    except Exception as e:  
        return False, f"Немає підключення до БД: {e}"


def _clean(value) -> float | None:
    
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return float(value)


def _get_or_create_dataset(
    cur, name: str, n_samples: int | None, n_features: int | None, description: str
) -> int:
    """Знайти набір за назвою або створити новий; повернути його id."""
    cur.execute("SELECT id FROM datasets WHERE name = %s", (name,))
    row = cur.fetchone()
    if row:
        return row[0]
    cur.execute(
        "INSERT INTO datasets (name, n_samples, n_features, description) "
        "VALUES (%s, %s, %s, %s) RETURNING id",
        (name, n_samples, n_features, description),
    )
    return cur.fetchone()[0]


def _get_method_id(cur, code: str) -> int:
    """Знайти id методу за кодом (PCA/SVD/Autoencoder/VAE)."""
    cur.execute("SELECT id FROM methods WHERE code = %s", (code,))
    row = cur.fetchone()
    if row:
        return row[0]
    cur.execute(
        "INSERT INTO methods (code, name, category) VALUES (%s, %s, %s) RETURNING id",
        (code, code, "other"),
    )
    return cur.fetchone()[0]


def save_experiment(
    result: MethodResult,
    *,
    n_samples: int | None = None,
    n_features: int | None = None,
    description: str = "",
    scaler: str = "",
) -> int:
    """Зберегти один результат методу в таблицю experiments. Повертає id запису."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            dataset_id = _get_or_create_dataset(
                cur, result.dataset, n_samples, n_features, description
            )
            method_id = _get_method_id(cur, result.method)
            cur.execute(
                """
                INSERT INTO experiments
                    (dataset_id, method_id, n_components, scaler, mse, mae, r2,
                     trustworthiness, compression_ratio, knn_accuracy, elapsed_sec, params)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    dataset_id, method_id, result.n_components, scaler or None,
                    _clean(result.mse), _clean(result.mae), _clean(result.r2),
                    _clean(result.trustworthiness), _clean(result.compression_ratio),
                    _clean(result.knn_accuracy), _clean(result.elapsed_sec),
                    Json(result.params or {}),
                ),
            )
            new_id = cur.fetchone()[0]
        conn.commit()
    return new_id


def fetch_history(limit: int = 200) -> pd.DataFrame:
    """Повернути історію експериментів (з назвами методу й набору) як DataFrame."""
    columns = [
        "Дата", "Набір", "Метод", "Компонент", "MSE", "MAE", "R²",
        "Trustworthiness", "Точність KNN", "Стиснення, x", "Час, с",
    ]
    query = """
        SELECT e.created_at, d.name, m.code, e.n_components,
               e.mse, e.mae, e.r2, e.trustworthiness,
               e.knn_accuracy, e.compression_ratio, e.elapsed_sec
        FROM experiments e
        JOIN datasets d ON d.id = e.dataset_id
        JOIN methods  m ON m.id = e.method_id
        ORDER BY e.created_at DESC
        LIMIT %s
    """
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(query, (limit,))
        rows = cur.fetchall()
    return pd.DataFrame(rows, columns=columns)
