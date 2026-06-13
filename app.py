
from __future__ import annotations

import streamlit as st

from core import data_loader
from ui import (
    state,
    tab_autoencoder,
    tab_compare,
    tab_data,
    tab_linear,
    tab_methodology,
    tab_reconstruction,
    tab_vae,
    theme,
)


@st.cache_data(show_spinner=False)
def _load_builtin_cached(key: str):
    
    return data_loader.load_builtin(key)


def sidebar() -> None:
    
    st.sidebar.title("Зменшення розмірності")
    st.sidebar.caption("Дипломний проєкт: автоенкодери та лінійна алгебра")

    source = st.sidebar.radio("Джерело даних", ["Готовий набір", "Власний CSV"])

    if source == "Готовий набір":
        key = st.sidebar.selectbox(
            "Набір даних",
            options=list(data_loader.BUILTIN_DATASETS.keys()),
            format_func=lambda k: data_loader.BUILTIN_DATASETS[k],
        )
        if st.sidebar.button("Завантажити набір"):
            try:
                with st.spinner("Завантаження..."):
                    st.session_state["dataset"] = _load_builtin_cached(key)
                st.session_state["preprocess"] = None
                st.session_state["results"] = {}
                st.sidebar.success("Набір завантажено.")
            except Exception as e:  
                st.sidebar.error(
                    f"Не вдалося завантажити набір. {e}\n\n"
                    "Для MNIST потрібен інтернет при першому завантаженні."
                )
    else:
        uploaded = st.sidebar.file_uploader("CSV-файл", type=["csv"])
        if uploaded is not None and st.sidebar.button("Завантажити CSV"):
            st.session_state["dataset"] = data_loader.load_csv(uploaded)
            st.session_state["preprocess"] = None
            st.session_state["results"] = {}
            st.sidebar.success("Файл завантажено.")

    ds = state.get_dataset()
    if ds is not None:
        st.sidebar.divider()
        st.sidebar.write(f"**Поточний набір:** {ds.name}")
        st.sidebar.write(f"{ds.n_samples} рядків × {ds.n_features} ознак")
        pre = state.get_preprocess()
        st.sidebar.write("Препроцесинг:", "виконано" if pre else "очікує")
        results = state.get_results()
        if results:
            st.sidebar.write(f"Запущено методів: {len(results)}")

    st.sidebar.divider()
    with st.sidebar:
        theme.sidebar_legend()
        st.caption("Локальний веб-застосунок. Дані обробляються лише на вашому "
                   "комп'ютері та нікуди не передаються.")


def main() -> None:
    st.set_page_config(
        page_title="Зменшення розмірності",
        layout="wide",
    )
    theme.apply()
    state.init_state()
    sidebar()

    theme.hero(
        "Зменшення розмірності даних",
        "Порівняння методів лінійної алгебри (PCA, SVD) та автоенкодерів (AE, VAE)",
    )

    tabs = st.tabs([
        "Дані",
        "Лінійні методи",
        "Автоенкодер",
        "VAE",
        "Порівняння",
        "Реконструкція",
        "Методологія",
    ])
    with tabs[0]:
        tab_data.render()
    with tabs[1]:
        tab_linear.render()
    with tabs[2]:
        tab_autoencoder.render()
    with tabs[3]:
        tab_vae.render()
    with tabs[4]:
        tab_compare.render()
    with tabs[5]:
        tab_reconstruction.render()
    with tabs[6]:
        tab_methodology.render()

    theme.footer()


if __name__ == "__main__":
    main()
