
from __future__ import annotations

import streamlit as st


def render() -> None:
    st.header("Методологія дослідження")

    st.subheader("Мета та завдання")
    st.markdown(
        "**Мета:** дослідити та програмно реалізувати методи зменшення "
        "розмірності даних на основі лінійної алгебри (PCA, SVD) та автоенкодерів "
        "(AE, VAE), порівняти їх ефективність.\n\n"
        "**Завдання:** реалізувати методи, забезпечити завантаження й попередню "
        "обробку даних, обчислити метрики якості, візуалізувати результати, "
        "зберігати історію експериментів у базі даних."
    )

    _methods()
    _metrics()
    _technologies()
    _references()


def _methods() -> None:
    st.subheader("Методи зменшення розмірності")

    st.markdown("**1. Метод головних компонент (PCA)**")
    st.markdown(
        "Центрує дані та знаходить власні вектори коваріаційної матриці "
        "$C = \\frac{1}{n-1} X_c^{T} X_c$. Головні компоненти — власні вектори з "
        "найбільшими власними значеннями $\\lambda_i$, що дорівнюють поясненій "
        "дисперсії. Проєкція: $Z = X_c W_k$, відновлення: $\\hat{X} = Z W_k^{T} + \\mu$."
    )
    st.latex(r"C = V \Lambda V^{T}, \quad Z = X_c W_k, \quad \hat{X} = Z W_k^{T} + \mu")

    st.markdown("**2. Сингулярний розклад (SVD)**")
    st.markdown(
        "Розкладає центровану матрицю даних на три множники. Праві сингулярні "
        "вектори (стовпці $V$) задають ті самі напрямки, що й PCA, але обчислюються "
        "стабільніше. Звʼязок: $\\lambda_i = \\sigma_i^2 / (n-1)$."
    )
    st.latex(r"X_c = U \Sigma V^{T}")

    st.markdown("**3. Автоенкодер (AE)**")
    st.markdown(
        "Нейронна мережа «енкодер–декодер». Енкодер $f$ стискає вхід у латент $z$, "
        "декодер $g$ відновлює його. Навчається мінімізувати похибку відновлення. "
        "Нелінійні активації дозволяють вловлювати нелінійні залежності."
    )
    st.latex(r"z = f(x), \quad \hat{x} = g(z), \quad \mathcal{L} = \|x - \hat{x}\|^2")

    st.markdown("**4. Варіаційний автоенкодер (VAE)**")
    st.markdown(
        "Кодує вхід у розподіл $(\\mu, \\sigma)$, семплює $z$ за трюком "
        "репараметризації та додає KL-регуляризацію до $N(0, 1)$."
    )
    st.latex(r"z = \mu + \sigma \odot \varepsilon, \quad "
             r"\mathcal{L} = \mathcal{L}_{rec} + \beta \, D_{KL}\big(q(z|x)\,\|\,N(0,1)\big)")


def _metrics() -> None:
    st.subheader("Метрики оцінювання")
    st.markdown(
        "- **MSE** — середньоквадратична похибка відновлення (менше = краще).\n"
        "- **MAE** — середня абсолютна похибка (стійкіша до викидів).\n"
        "- **R²** — частка збереженої дисперсії (ближче до 1 = краще).\n"
        "- **Trustworthiness** — збереження локальної структури сусідства (0..1).\n"
        "- **Точність KNN** — точність класифікації на стиснених даних "
        "(перевіряє корисність представлення).\n"
        "- **Коефіцієнт стиснення** — у скільки разів зменшено розмірність.\n"
        "- **Час виконання** — обчислювальна вартість методу."
    )


def _technologies() -> None:
    st.subheader("Технології")
    st.markdown(
        "- **Python 3.12**, інтерфейс — **Streamlit** (локальний веб-застосунок);\n"
        "- **NumPy** (ручна реалізація PCA/SVD), **pandas**, **scikit-learn** (еталон, метрики);\n"
        "- **PyTorch** — автоенкодер і VAE;\n"
        "- **Plotly** та **Matplotlib** — візуалізація;\n"
        "- **PostgreSQL** — збереження історії експериментів."
    )


def _references() -> None:
    st.subheader("Джерела")
    st.markdown(
        "1. Jolliffe I. T. Principal Component Analysis. — Springer, 2002.\n"
        "2. Golub G. H., Van Loan C. F. Matrix Computations. — JHU Press, 2013.\n"
        "3. Hinton G. E., Salakhutdinov R. R. Reducing the Dimensionality of Data "
        "with Neural Networks // Science. — 2006.\n"
        "4. Kingma D. P., Welling M. Auto-Encoding Variational Bayes // "
        "arXiv:1312.6114. — 2013.\n"
        "5. Goodfellow I., Bengio Y., Courville A. Deep Learning. — MIT Press, 2016.\n"
        "6. van der Maaten L., Hinton G. Visualizing Data using t-SNE // JMLR. — 2008.\n"
        "7. Pedregosa F. et al. Scikit-learn: Machine Learning in Python // JMLR. — 2011."
    )
