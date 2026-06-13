
from __future__ import annotations

import streamlit as st

BG = "#0B0E14"            
PANEL = "#151B26"         
CARD = "#1A2230"          
BORDER = "#2A3343"        
TEXT = "#E4E8F1"          
MUTED = "#8B95A7"         
ACCENT = "#7C9CFF"        
ACCENT2 = "#A77CFF"       

_CSS = f"""
<style>
/* ── Загальний фон із легким градієнтом ─────────────────────────── */
.stApp {{
    background:
        radial-gradient(1200px 600px at 15% -10%, rgba(124,156,255,0.10), transparent 60%),
        radial-gradient(1000px 500px at 100% 0%, rgba(167,124,255,0.08), transparent 55%),
        {BG};
}}

/* Прибираємо стандартну "шапку" Streamlit */
[data-testid="stHeader"] {{ background: transparent; }}

/* Основний блок на всю ширину (без жорсткої прив'язки до центру) */
.block-container {{
    padding-top: 2.2rem;
    padding-left: 3.5rem;
    padding-right: 3.5rem;
    max-width: 100%;
}}

/* ── Бічна панель ───────────────────────────────────────────────── */
[data-testid="stSidebar"] {{
    background: {PANEL};
    border-right: 1px solid {BORDER};
}}
[data-testid="stSidebar"] .stRadio, [data-testid="stSidebar"] .stSelectbox {{
    color: {TEXT};
}}

/* ── Заголовок-герой ────────────────────────────────────────────── */
.hero {{
    padding: 1.6rem 1.8rem;
    border-radius: 18px;
    background: linear-gradient(135deg, rgba(124,156,255,0.14), rgba(167,124,255,0.10));
    border: 1px solid {BORDER};
    margin-bottom: 1.4rem;
}}
.hero h1 {{
    margin: 0;
    font-size: 1.9rem;
    font-weight: 800;
    background: linear-gradient(90deg, {ACCENT}, {ACCENT2});
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}}
.hero p {{ margin: .45rem 0 0; color: {MUTED}; font-size: 1rem; }}

/* ── Вкладки у вигляді "пігулок" ────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {{
    gap: 6px;
    background: {PANEL};
    padding: 6px;
    border-radius: 14px;
    border: 1px solid {BORDER};
}}
.stTabs [data-baseweb="tab"] {{
    height: auto;
    padding: 8px 16px;
    border-radius: 10px;
    color: {MUTED};
    background: transparent;
    font-weight: 600;
}}
.stTabs [aria-selected="true"] {{
    background: linear-gradient(135deg, {ACCENT}, {ACCENT2}) !important;
    color: #0B0E14 !important;
}}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{
    background: transparent;
}}

/* ── Кнопки ─────────────────────────────────────────────────────── */
.stButton > button, .stDownloadButton > button {{
    border-radius: 10px;
    border: 1px solid {BORDER};
    font-weight: 600;
    transition: transform .08s ease, box-shadow .15s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    transform: translateY(-1px);
    box-shadow: 0 6px 18px rgba(124,156,255,0.25);
    border-color: {ACCENT};
}}
/* Головна кнопка (type="primary") — градієнтна */
.stButton > button[kind="primary"] {{
    background: linear-gradient(135deg, {ACCENT}, {ACCENT2});
    color: #0B0E14;
    border: none;
}}

/* ── Метрики як картки ──────────────────────────────────────────── */
[data-testid="stMetric"] {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 14px 16px;
}}
[data-testid="stMetricValue"] {{ color: {ACCENT}; font-weight: 700; }}
[data-testid="stMetricLabel"] {{ color: {MUTED}; }}

/* ── Розгортувані блоки та таблиці ──────────────────────────────── */
[data-testid="stExpander"] {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 14px;
}}
[data-testid="stDataFrame"] {{
    border: 1px solid {BORDER};
    border-radius: 12px;
}}

/* ── Повідомлення (info/success) тонші та м'якші ────────────────── */
[data-testid="stAlert"] {{ border-radius: 12px; }}

/* Заголовки секцій */
h2, h3 {{ color: {TEXT}; font-weight: 700; }}

/* ── Скромний інформаційний блок (бічна панель) ─────────────────── */
.side-note {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 12px 14px;
    margin-top: .4rem;
}}
.side-note .t {{ color: {TEXT}; font-weight: 600; font-size: .9rem; margin-bottom: .4rem; }}
.side-note ul {{ margin: 0; padding-left: 1.1rem; }}
.side-note li {{ color: {MUTED}; font-size: .83rem; line-height: 1.6; }}
.side-note li b {{ color: {TEXT}; font-weight: 600; }}

/* ── Футер ──────────────────────────────────────────────────────── */
.app-footer {{
    margin-top: 2.5rem;
    padding: 1.2rem 0 .6rem;
    border-top: 1px solid {BORDER};
    color: {MUTED};
    font-size: .82rem;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: .5rem;
}}
</style>
"""


def apply() -> None:
    """Застосувати CSS-оформлення (викликати один раз на старті сторінки)."""
    st.markdown(_CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    """Відрендерити градієнтний заголовок-герой угорі сторінки."""
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def sidebar_legend() -> None:
    """Коротка довідка по методах у бічній панелі (заповнює порожнечу знизу)."""
    st.markdown(
        """
        <div class="side-note">
          <div class="t">Методи у застосунку</div>
          <ul>
            <li><b>PCA</b> — головні компоненти (лінійна алгебра)</li>
            <li><b>SVD</b> — сингулярний розклад (лінійна алгебра)</li>
            <li><b>Autoencoder</b> — нейромережа (нелінійний)</li>
            <li><b>VAE</b> — варіаційний автоенкодер</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def footer() -> None:
    """Нижній колонтитул сторінки."""
    st.markdown(
        '<div class="app-footer">'
        '<span>Дипломний проєкт · Зменшення розмірності даних</span>'
        '<span>Python · Streamlit · PyTorch · scikit-learn</span>'
        "</div>",
        unsafe_allow_html=True,
    )
