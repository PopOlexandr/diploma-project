
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler


@dataclass
class PreprocessResult:
    

    X: np.ndarray
    feature_names: list[str]
    scaler: object
    report: list[str]
    scaler_name: str = ""


def select_numeric(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    numeric = df.select_dtypes(include=[np.number])
    dropped = [c for c in df.columns if c not in numeric.columns]
    return numeric, dropped


def preprocess(
    df: pd.DataFrame,
    *,
    scaler: str = "standard",
    impute_strategy: str = "mean",
) -> PreprocessResult:
    """Повний конвеєр препроцесингу.

    Args:
        df: Вхідна таблиця (може містити нечислові стовпці й пропуски).
        scaler: ``"standard"`` (середнє 0, дисперсія 1) або ``"minmax"`` (діапазон 0..1).
            Для зображень зазвичай зручніше ``"minmax"``.
        impute_strategy: Стратегія заповнення пропусків (``"mean"``, ``"median"``).

    Returns:
        :class:`PreprocessResult`.
    """
    report: list[str] = []

    numeric_df, dropped = select_numeric(df)
    if dropped:
        report.append(f"Відкинуто нечислові стовпці: {', '.join(map(str, dropped))}.")
    if numeric_df.shape[1] == 0:
        raise ValueError("У наборі немає числових ознак для зменшення розмірності.")

    n_missing = int(numeric_df.isna().sum().sum())
    if n_missing:
        imputer = SimpleImputer(strategy=impute_strategy)
        values = imputer.fit_transform(numeric_df)
        report.append(f"Заповнено {n_missing} пропущених значень стратегією «{impute_strategy}».")
    else:
        values = numeric_df.to_numpy()
        report.append("Пропущених значень не виявлено.")

    if scaler == "standard":
        sc = StandardScaler()
        report.append("Масштабування: StandardScaler (середнє=0, дисперсія=1).")
    elif scaler == "minmax":
        sc = MinMaxScaler()
        report.append("Масштабування: MinMaxScaler (діапазон 0..1).")
    else:
        raise ValueError(f"Невідомий масштабувальник: {scaler!r}")

    X = sc.fit_transform(values).astype(np.float32)
    report.append(f"Підсумок: {X.shape[0]} рядків × {X.shape[1]} ознак.")

    return PreprocessResult(
        X=X,
        feature_names=list(numeric_df.columns),
        scaler=sc,
        report=report,
        scaler_name=scaler,
    )
