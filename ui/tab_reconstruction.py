
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core import visualization as viz
from . import state


def render() -> None:
    st.header("6. Реконструкція")
    _explanation()

    pre = state.require_preprocess()
    if pre is None:
        return

    results = state.get_results()
    if not results:
        st.info("Спочатку запустіть методи на попередніх вкладках.")
        return

    ds = state.get_dataset()
    X = pre.X

    if ds.is_image and ds.image_shape is not None:
        _image_reconstruction(ds, X, results)
    else:
        _tabular_reconstruction(X, pre, results)

    _error_distribution(X, results)
    _download_latent(results)


def _error_distribution(X, results) -> None:
    available = {n: r for n, r in results.items() if r.reconstructed is not None}
    if not available:
        return
    st.divider()
    st.subheader("Розподіл похибки по обʼєктах")
    method = st.selectbox("Метод", list(available.keys()), key="errdist_method")
    recon = available[method].reconstructed
    per_sample = np.mean((np.asarray(X) - np.asarray(recon)) ** 2, axis=1)
    st.pyplot(viz.error_distribution(per_sample, f"{method}: похибка відновлення"))
    st.caption("Показує, на скількох обʼєктах метод відновлює дані добре, а де "
               "помиляється сильно (правий «хвіст» — найгірше відновлені обʼєкти).")


def _explanation() -> None:
    st.caption("Наочна перевірка: наскільки добре кожен метод відновлює дані після стиснення.")
    with st.expander("Що показує ця вкладка"):
        st.markdown(
            "Зменшення розмірності — це стиснення з втратами: частина інформації "
            "неминуче губиться. Ця вкладка показує, **що саме втрачається**.\n\n"
            "- Для **зображень** (Digits, MNIST) виводиться сітка: оригінали та їх "
            "відновлення кожним методом. Чим розмитіше чи спотвореніше відновлення — "
            "тим більше інформації втрачено.\n"
            "- Для **табличних даних** показано оригінальні та відновлені значення "
            "ознак і їх абсолютну різницю.\n\n"
            "Унизу можна **експортувати стиснене представлення** даних у CSV — "
            "наприклад, щоб використати його як вхід для інших алгоритмів."
        )


def _image_reconstruction(ds, X, results) -> None:
    st.subheader("Оригінал vs відновлення")
    n = st.slider("Кількість прикладів", 4, 12, 8, key="recon_n")

    reconstructions = {
        name: res.reconstructed
        for name, res in results.items()
        if res.reconstructed is not None
    }
    if not reconstructions:
        st.info("Немає збережених реконструкцій.")
        return

    fig = viz.image_reconstruction_grid(X, reconstructions, ds.image_shape, n=n)
    st.pyplot(fig)
    st.caption("Верхній рядок — оригінали, нижче — відновлення кожним методом. "
               "Чим ближче до оригіналу, тим краще метод зберіг інформацію.")


def _tabular_reconstruction(X, pre, results) -> None:
    st.subheader("Оригінал vs відновлення (перші рядки)")
    method = st.selectbox("Метод", list(results.keys()), key="recon_method")
    res = results[method]
    if res.reconstructed is None:
        st.info("Для цього методу немає збережених реконструкцій.")
        return

    n = 5
    cols = pre.feature_names
    orig = pd.DataFrame(X[:n], columns=cols)
    recon = pd.DataFrame(res.reconstructed[:n], columns=cols)
    diff = (orig - recon).abs()

    st.write("**Оригінал (нормалізований):**")
    st.dataframe(orig, use_container_width=True)
    st.write(f"**Відновлення ({method}):**")
    st.dataframe(recon, use_container_width=True)
    st.write("**Абсолютна різниця:**")
    st.dataframe(diff.style.background_gradient(cmap="Reds"), use_container_width=True)


def _download_latent(results) -> None:
    st.divider()
    st.subheader("Експорт стиснених даних")
    method = st.selectbox("Метод для експорту", list(results.keys()), key="export_method")
    res = results[method]
    if res.latent is None:
        st.info("Немає латентного представлення для експорту.")
        return

    cols = [f"компонента_{i + 1}" for i in range(res.latent.shape[1])]
    df = pd.DataFrame(res.latent, columns=cols)
    st.download_button(
        f"Завантажити стиснені дані ({method}, CSV)",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"стиснено_{method}.csv",
        mime="text/csv",
    )
