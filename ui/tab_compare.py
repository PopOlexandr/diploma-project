
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import database
from core import metrics
from core import report
from core import visualization as viz
from . import state


def render() -> None:
    st.header("5. Порівняння методів")
    _explanation()

    results = state.get_results()
    if not results:
        st.info("Поки немає результатів. Запустіть хоча б один метод на попередніх вкладках.")
        return

    rows = [r.to_row() for r in results.values()]
    df = pd.DataFrame(rows)

    st.subheader("Зведена таблиця")
    st.dataframe(df, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(viz.comparison_bar(rows, "MSE"), use_container_width=True)
    with c2:
        st.plotly_chart(viz.comparison_bar(rows, "R²"), use_container_width=True)
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(viz.comparison_bar(rows, "Trustworthiness"), use_container_width=True)
    with c4:
        st.plotly_chart(viz.comparison_bar(rows, "Точність KNN"), use_container_width=True)

    _baseline_knn()
    _conclusion(df)
    _recommendation(rows)
    _guidance_table()
    _tsne_section()

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "Завантажити таблицю (CSV)",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name="порівняння_методів.csv",
        mime="text/csv",
        use_container_width=True,
    )
    ds = state.get_dataset()
    pre = state.get_preprocess()
    baseline = None
    if pre is not None and ds is not None and ds.target is not None:
        baseline = metrics.classification_accuracy(pre.X, ds.target)
    md = report.build_report(
        results,
        dataset_name=ds.name if ds else "—",
        n_samples=ds.n_samples if ds else None,
        n_features=pre.X.shape[1] if pre else None,
        scaler=pre.scaler_name if pre else "",
        baseline_knn=baseline,
    )
    dl2.download_button(
        "Завантажити звіт (Markdown)",
        data=md.encode("utf-8"),
        file_name="звіт.md",
        mime="text/markdown",
        use_container_width=True,
    )

    _database_section()


def _explanation() -> None:
    st.caption("Зведене порівняння всіх запущених методів за єдиними метриками.")
    with st.expander("Як читати результати"):
        st.markdown(
            "Кожен метод стискає дані, а потім відновлює їх назад. Якість оцінюється "
            "за тим, наскільки відновлені дані близькі до оригіналу:\n\n"
            "- **MSE** (середньоквадратична похибка) — середній квадрат різниці між "
            "оригіналом і відновленням. **Менше — краще** (0 = ідеальне відновлення).\n"
            "- **R²** (коефіцієнт детермінації) — частка дисперсії даних, яку метод "
            "зберіг. **Ближче до 1 — краще**.\n"
            "- **Час** — тривалість виконання методу (для лінійних — обчислення, для "
            "нейромереж — навчання).\n\n"
            "Порівняння варто проводити за **однакової кількості компонент** для всіх "
            "методів. Лінійні методи зазвичай швидші, нейромережеві — точніші на даних "
            "зі складною нелінійною структурою."
        )



_GOALS = {
    "Візуалізація даних (2D/3D)": (
        "Trustworthiness", True,
        "зберігає взаємне розташування точок — це головне для наочних карт",
    ),
    "Класифікація на стиснених даних": (
        "Точність KNN", True,
        "найкраще зберігає корисний для розрізнення класів сигнал",
    ),
    "Точність відновлення (мінімум втрат)": (
        "R²", True,
        "відновлює дані з найменшою втратою інформації",
    ),
    "Швидкодія": (
        "Час, с", False,
        "виконується найшвидше",
    ),
}


def _recommendation(rows: list[dict]) -> None:
    st.subheader("Рекомендація методу під задачу")
    st.caption("Оберіть, що для вас найважливіше — програма підкаже метод за "
               "відповідною метрикою (прозоро, без «чорної скриньки»).")

    goal = st.selectbox("Найважливіша задача", list(_GOALS), key="rec_goal")
    column, higher_better, reason = _GOALS[goal]

    valid = [r for r in rows if r[column] == r[column]]  # != nan
    if not valid:
        st.info("Для цієї задачі метрика недоступна для поточних даних "
                "(наприклад, класифікація потребує міток класів).")
        return

    ranked = sorted(valid, key=lambda r: r[column], reverse=higher_better)
    best = ranked[0]
    unit = " с" if column == "Час, с" else ""
    st.success(f"Для задачі «{goal}» найкраще підходить **{best['Метод']}** "
               f"({column} = {best[column]}{unit}) — {reason}.")

    st.markdown("**Рейтинг методів за обраною метрикою:**")
    medals = ["1.", "2.", "3.", "4.", "5."]
    for i, r in enumerate(ranked):
        st.markdown(f"{medals[i] if i < len(medals) else f'{i+1}.'} "
                    f"**{r['Метод']}** — {column}: {r[column]}{unit}")


def _guidance_table() -> None:
    with st.expander("Довідник: коли який метод застосовувати"):
        guide = pd.DataFrame(
            [
                ["PCA", "лінійний", "швидкий, інтерпретований, детермінований",
                 "лінійні залежності, швидкий аналіз, відбір ознак"],
                ["SVD", "лінійний", "чисельно стабільний, основа багатьох методів",
                 "великі/розріджені матриці, та сама задача, що й PCA"],
                ["Autoencoder", "нелінійний", "вловлює складні нелінійні структури",
                 "зображення, складні нелінійні залежності"],
                ["VAE", "нелінійний, імовірнісний", "структурований латент + генерація",
                 "генерація нових даних, згладжений латентний простір"],
            ],
            columns=["Метод", "Тип", "Сильні сторони", "Коли застосовувати"],
        )
        st.dataframe(guide, hide_index=True, use_container_width=True)
        st.caption("Загальне правило: лінійні методи — швидкі й прості, нейромережеві — "
                   "сильніші на нелінійних даних, але потребують навчання.")


def _baseline_knn() -> None:
    """Базова точність KNN на ПОВНИХ (нестиснених) даних — орієнтир для порівняння."""
    pre = state.get_preprocess()
    ds = state.get_dataset()
    if pre is None or ds is None or ds.target is None:
        return
    acc = metrics.classification_accuracy(pre.X, ds.target)
    if acc != acc: 
        return
    st.info(f"**Базова точність KNN на повних даних** ({pre.X.shape[1]} ознак): "
            f"**{acc:.4f}**. Порівняйте з точністю на стиснених даних вище — "
            f"наскільки методи зберегли корисний для класифікації сигнал.")


def _tsne_section() -> None:
    st.subheader("t-SNE: еталонна 2D-карта даних")
    st.caption("Нелінійний метод візуалізації вихідних даних. Слугує орієнтиром: "
               "якщо класи добре розділяються на t-SNE, від методів стиснення "
               "очікуємо схожого розділення.")
    pre = state.get_preprocess()
    ds = state.get_dataset()
    if pre is None or ds is None:
        return
    if st.button("Побудувати t-SNE"):
        with st.spinner("Обчислення t-SNE (може зайняти кілька секунд)..."):
            emb, idx = viz.tsne_2d(pre.X)
            target = ds.target
            if target is not None and idx is not None:
                target = target[idx]
            st.session_state["tsne_fig"] = viz.scatter_latent(
                emb, target, ds.target_names, "t-SNE (2D)"
            )
    if "tsne_fig" in st.session_state:
        st.plotly_chart(st.session_state["tsne_fig"], use_container_width=True)


def _database_section() -> None:
    st.divider()
    st.subheader("Історія експериментів (база даних)")

    ok, msg = database.test_connection()
    if not ok:
        st.warning(f"{msg}\n\nПеревірте, що PostgreSQL запущено, база `dim_reduction` "
                   "створена, а файл `.env` налаштовано.")
        return
    st.caption("Підключення до PostgreSQL активне. Результати можна зберегти "
               "та порівнювати між сеансами.")

    results = state.get_results()
    ds = state.get_dataset()
    pre = state.get_preprocess()

    c1, c2 = st.columns(2)
    if c1.button("Зберегти поточні результати в БД"):
        if not results:
            st.info("Немає результатів для збереження.")
        else:
            try:
                saved = 0
                for res in results.values():
                    database.save_experiment(
                        res,
                        n_samples=ds.n_samples if ds else None,
                        n_features=pre.X.shape[1] if pre else None,
                        description=ds.description if ds else "",
                        scaler=pre.scaler_name if pre else "",
                    )
                    saved += 1
                st.success(f"Збережено записів: {saved}.")
                st.session_state["db_history_shown"] = True
            except Exception as e:
                st.error(f"Помилка збереження: {e}")

    if c2.button("Показати / оновити історію"):
        st.session_state["db_history_shown"] = True

    if st.session_state.get("db_history_shown"):
        try:
            hist = database.fetch_history()
            if hist.empty:
                st.info("Історія поки порожня.")
            else:
                st.dataframe(hist, use_container_width=True)
        except Exception as e:
            st.error(f"Помилка читання історії: {e}")


def _conclusion(df: pd.DataFrame) -> None:
    st.subheader("Висновок")
    best_mse = df.loc[df["MSE"].idxmin()]
    best_r2 = df.loc[df["R²"].idxmax()]
    fastest = df.loc[df["Час, с"].idxmin()]

    lines = [
        f"- Найменша похибка відновлення (**MSE**): **{best_mse['Метод']}** "
        f"({best_mse['MSE']:.5f}).",
        f"- Найбільше збереженої інформації (**R²**): **{best_r2['Метод']}** "
        f"({best_r2['R²']:.4f}).",
    ]
    if df["Trustworthiness"].notna().any():
        best_tw = df.loc[df["Trustworthiness"].idxmax()]
        lines.append(
            f"- Найкраще збережена структура сусідства (**Trustworthiness**): "
            f"**{best_tw['Метод']}** ({best_tw['Trustworthiness']:.4f})."
        )
    if df["Точність KNN"].notna().any():
        best_knn = df.loc[df["Точність KNN"].idxmax()]
        lines.append(
            f"- Найвища точність класифікації на стиснених даних (**KNN**): "
            f"**{best_knn['Метод']}** ({best_knn['Точність KNN']:.4f})."
        )
    lines.append(f"- Найшвидший метод: **{fastest['Метод']}** ({fastest['Час, с']:.3f} с).")
    st.markdown("\n".join(lines))
    st.caption("Лінійні методи (PCA/SVD) зазвичай швидші та сильні на лінійних даних; "
               "автоенкодери виграють там, де у даних є нелінійна структура.")
