
from __future__ import annotations

import streamlit as st

import numpy as np
import pandas as pd

from core import metrics
from core import visualization as viz
from core.linear_methods import PCAManual, SVDManual, verify_against_sklearn
from . import state


def render() -> None:
    st.header("2. Лінійні методи (PCA / SVD)")
    _theory()
    pre = state.require_preprocess()
    if pre is None:
        return

    ds = state.get_dataset()
    X = pre.X
    max_k = X.shape[1]

    n_components = st.slider(
        "Кількість компонент", 1, max_k, min(2, max_k), key="lin_k",
        help="До скількох вимірів стискати дані. Менше — сильніше стиснення, "
             "але більша втрата інформації.",
    )

    if st.button("Виконати PCA та SVD", type="primary"):
        _run(ds, X, n_components)

    _show_saved(ds)


def _theory() -> None:
    with st.expander("Теорія методу"):
        st.markdown(
            "**Метод головних компонент (PCA)** шукає ортогональні напрямки "
            "(головні компоненти), уздовж яких дисперсія даних максимальна. "
            "Ці напрямки є власними векторами коваріаційної матриці; відповідні "
            "власні значення показують частку поясненої дисперсії. Дані "
            "проєктуються на перші *k* компонент.\n\n"
            "**Сингулярний розклад (SVD)** подає матрицю даних у вигляді "
            "$X = U\\Sigma V^{T}$. Перші *k* правих сингулярних векторів (рядки "
            "$V^{T}$) задають ті самі напрямки, що й PCA для центрованих даних, "
            "але обчислюються чисельно стабільніше — без явного формування "
            "коваріаційної матриці.\n\n"
            "Обидва методи **лінійні**: вони можуть вловити лише лінійні "
            "залежності між ознаками. У застосунку вони реалізовані вручну "
            "засобами `numpy.linalg`, а коректність звіряється зі `scikit-learn`."
        )


def _run(ds, X, k) -> None:
    with metrics.timer() as t:
        pca = PCAManual(k).fit(X)
        recon_pca = pca.reconstruct(X)
    state.save_result(metrics.evaluate(
        method="PCA", dataset=ds.name, n_components=k, X=X,
        latent=pca.transform(X), reconstructed=recon_pca, elapsed_sec=t.elapsed,
        target=ds.target,
    ))
    st.session_state["pca_eigenvalues"] = pca.all_eigenvalues_

    with metrics.timer() as t:
        svd = SVDManual(k).fit(X)
        recon_svd = svd.reconstruct(X)
    state.save_result(metrics.evaluate(
        method="SVD", dataset=ds.name, n_components=k, X=X,
        latent=svd.transform(X), reconstructed=recon_svd, elapsed_sec=t.elapsed,
        target=ds.target,
    ))

    st.session_state["pca_check"] = verify_against_sklearn(X, k)
    st.session_state["components_analysis"] = _components_analysis(X)
    ratio = pca.explained_variance_ratio_
    st.session_state["linear_values"] = pd.DataFrame({
        "Компонента": range(1, k + 1),
        "Власне значення (PCA)": np.round(pca.explained_variance_, 5),
        "Сингулярне число (SVD)": np.round(svd.singular_values_, 5),
        "Пояснена дисперсія": np.round(ratio, 4),
        "Накопичена дисперсія": np.round(np.cumsum(ratio), 4),
    })
    st.session_state["linear_cumvar"] = float(np.sum(ratio))
    st.success("PCA та SVD виконано.")


def _components_analysis(X: np.ndarray, max_k: int = 15):
    max_k = min(max_k, X.shape[1])
    full = PCAManual(max_k).fit(X)
    mean = full.mean_
    Xc = X - mean
    ks, mses = [], []
    for k in range(1, max_k + 1):
        comp = full.components_[:k]
        recon = (Xc @ comp.T) @ comp + mean
        ks.append(k)
        mses.append(float(np.mean((X - recon) ** 2)))
    return ks, mses


def _show_saved(ds) -> None:
    results = state.get_results()
    if "PCA" not in results:
        return

    pca, svd = results["PCA"], results.get("SVD")

    cumvar = st.session_state.get("linear_cumvar")
    if cumvar is not None:
        st.success(f"Обрані {pca.n_components} компонент зберігають "
                   f"**{cumvar * 100:.1f}%** інформації (дисперсії) вихідних даних.")

    values = st.session_state.get("linear_values")
    if values is not None:
        st.subheader("Власні та сингулярні значення")
        st.dataframe(values, use_container_width=True, hide_index=True)
        st.caption("Власні значення коваріаційної матриці (PCA) та сингулярні числа "
                   "матриці даних (SVD) для кожної компоненти, а також частка "
                   "поясненої ними дисперсії.")

    st.subheader("Збережена інформація (Scree-plot)")
    eig = st.session_state.get("pca_eigenvalues")
    if eig is not None:
        st.pyplot(viz.scree_plot(eig))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**PCA**")
        st.metric("MSE", f"{pca.mse:.5f}")
        st.metric("R²", f"{pca.r2:.4f}")
        st.metric("Trustworthiness", f"{pca.trustworthiness:.4f}")
        st.metric("Точність KNN", state.fmt_metric(pca.knn_accuracy))
    with c2:
        if svd:
            st.markdown("**SVD**")
            st.metric("MSE", f"{svd.mse:.5f}")
            st.metric("R²", f"{svd.r2:.4f}")
            st.metric("Trustworthiness", f"{svd.trustworthiness:.4f}")
            st.metric("Точність KNN", state.fmt_metric(svd.knn_accuracy))

    analysis = st.session_state.get("components_analysis")
    if analysis is not None:
        st.subheader("Залежність похибки від кількості компонент")
        ks, mses = analysis
        st.pyplot(viz.mse_vs_components(ks, mses))
        st.caption("Як зменшується похибка відновлення (MSE) зі зростанням кількості "
                   "компонент. «Лікоть» на графіку підказує розумний компроміс між "
                   "стисненням і точністю.")

    check = st.session_state.get("pca_check")
    if check:
        ok = "збігається" if check["match"] else "НЕ збігається"
        st.info(f"Звірка ручного PCA зі scikit-learn: {ok} "
                f"(макс. розбіжність {check['max_abs_diff']:.2e}).")

    st.subheader("Проєкція в латентний простір")
    tab_pca, tab_svd = st.tabs(["PCA", "SVD"])
    with tab_pca:
        st.plotly_chart(viz.scatter_latent(pca.latent, ds.target, ds.target_names,
                                           "PCA — латентний простір"),
                        use_container_width=True)
    with tab_svd:
        if svd:
            st.plotly_chart(viz.scatter_latent(svd.latent, ds.target, ds.target_names,
                                               "SVD — латентний простір"),
                            use_container_width=True)
