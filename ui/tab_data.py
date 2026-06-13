from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from core import preprocessing
from core import visualization as viz
from . import state


def render() -> None:
    st.header("1. Дані")

    ds = state.get_dataset()
    if ds is None:
        _welcome()
        return

    st.subheader(f"Набір: {ds.name}")
    if ds.description:
        st.caption(ds.description)

    c1, c2, c3 = st.columns(3)
    c1.metric("Рядків", ds.n_samples)
    c2.metric("Ознак", ds.n_features)
    n_classes = len(ds.target_names) if ds.target_names else "—"
    c3.metric("Класів", n_classes)

    st.subheader("Перші записи")
    st.dataframe(ds.X.head(10), use_container_width=True)

    st.subheader("Опис ознак")
    st.dataframe(ds.X.describe().T, use_container_width=True)

    _data_quality(ds)
    _class_balance(ds)

    if not ds.is_image:
        _exploratory_plots(ds)

    st.divider()
    _preprocess_controls(ds)


def _data_quality(ds) -> None:
    numeric = ds.X.select_dtypes(include=[np.number])
    n_missing = int(ds.X.isna().sum().sum())
    n_non_numeric = ds.X.shape[1] - numeric.shape[1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Числових ознак", numeric.shape[1])
    c2.metric("Нечислових ознак", n_non_numeric)
    c3.metric("Пропущених значень", n_missing)


def _class_balance(ds) -> None:
    if ds.target is None or ds.target_names is None:
        return  
    labels = [ds.target_names[int(t)] for t in ds.target]
    counts = pd.Series(labels).value_counts().sort_index()
    with st.expander("Баланс класів", expanded=False):
        fig = px.bar(x=counts.index.astype(str), y=counts.values,
                     labels={"x": "Клас", "y": "Кількість"},
                     title="Розподіл обʼєктів за класами",
                     color_discrete_sequence=["#7C9CFF"])
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#E4E8F1")
        st.plotly_chart(fig, use_container_width=True)
        ratio = counts.max() / counts.min()
        msg = ("класи приблизно збалансовані" if ratio < 1.5
               else f"є дисбаланс класів (співвідношення {ratio:.1f}:1)")
        st.caption(f"Найбільший клас — {counts.max()} обʼєктів, найменший — "
                   f"{counts.min()}; {msg}.")


def _welcome() -> None:
    
    st.info("Щоб почати, оберіть набір даних або завантажте CSV-файл "
            "у бічній панелі ліворуч.")

    st.subheader("Про застосунок")
    st.markdown(
        "Програма призначена для **дослідження та порівняння методів зменшення "
        "розмірності даних**. Висока розмірність ускладнює аналіз і візуалізацію "
        "даних, тому її зменшують, намагаючись зберегти максимум корисної "
        "інформації. У роботі порівнюються два підходи:\n\n"
        "- **методи лінійної алгебри** — метод головних компонент (PCA) та "
        "сингулярний розклад (SVD);\n"
        "- **нейромережеві методи** — звичайний автоенкодер (AE) та варіаційний "
        "автоенкодер (VAE).\n\n"
        "Якість кожного методу оцінюється за похибкою відновлення даних "
        "(MSE та R²) і часом виконання."
    )

    st.subheader("Порядок роботи")
    st.markdown(
        "1. Обрати набір даних у бічній панелі та натиснути «Завантажити набір».\n"
        "2. На цій вкладці переглянути дані та виконати препроцесинг (нормалізацію).\n"
        "3. На вкладках методів задати параметри й запустити обчислення.\n"
        "4. На вкладці «Порівняння» проаналізувати зведену таблицю та графіки.\n"
        "5. На вкладці «Реконструкція» оцінити якість відновлення та експортувати "
        "результати."
    )


def _exploratory_plots(ds) -> None:
    numeric = ds.X.select_dtypes(include=[np.number])
    if numeric.shape[1] == 0:
        return

    with st.expander("Розподіл ознаки (гістограма)", expanded=True):
        col = st.selectbox("Ознака", numeric.columns, key="hist_col")
        fig, stats = viz.feature_histogram(numeric[col], col)
        st.plotly_chart(fig, use_container_width=True)
        m = st.columns(5)
        m[0].metric("Середнє", f"{stats['mean']:.2f}")
        m[1].metric("Медіана", f"{stats['median']:.2f}")
        m[2].metric("Ст. відхилення", f"{stats['std']:.2f}")
        m[3].metric("Мінімум", f"{stats['min']:.2f}")
        m[4].metric("Максимум", f"{stats['max']:.2f}")
        st.caption("Пунктирні лінії позначають середнє та медіану розподілу "
                   "(значення — у легенді та картках нижче).")

    with st.expander("Кореляційна матриця"):
        corr = numeric.corr()
        fig = px.imshow(corr, text_auto=".2f", aspect="auto",
                        color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        title="Кореляція між ознаками")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#E4E8F1")
        st.plotly_chart(fig, use_container_width=True)

    missing = ds.X.isna().sum()
    if missing.sum() > 0:
        st.warning(f"Виявлено пропущені значення: {int(missing.sum())} (буде заповнено при препроцесингу).")


def _preprocess_controls(ds) -> None:
    st.subheader("Препроцесинг")
    st.caption("PCA, SVD та автоенкодери чутливі до масштабу — ознаки потрібно нормалізувати.")

    c1, c2 = st.columns(2)
    scaler = c1.selectbox(
        "Масштабування",
        options=["standard", "minmax"],
        format_func=lambda s: {"standard": "StandardScaler (середнє=0, дисп.=1)",
                               "minmax": "MinMaxScaler (0..1)"}[s],
        index=1 if ds.is_image else 0,  
    )
    impute = c2.selectbox("Заповнення пропусків", options=["mean", "median"],
                          format_func=lambda s: {"mean": "Середнім", "median": "Медіаною"}[s])

    if st.button("Застосувати препроцесинг", type="primary"):
        try:
            pre = preprocessing.preprocess(ds.X, scaler=scaler, impute_strategy=impute)
        except ValueError as e:
            st.error(str(e))
            return
        st.session_state["preprocess"] = pre
        
        st.session_state["results"] = {}
        st.success("Готово! Тепер переходьте на вкладки методів.")
        for line in pre.report:
            st.write("•", line)
