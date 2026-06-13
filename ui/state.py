
from __future__ import annotations

import math

import streamlit as st

from core.data_loader import Dataset
from core.metrics import MethodResult
from core.preprocessing import PreprocessResult


def init_state() -> None:
    
    st.session_state.setdefault("dataset", None)      
    st.session_state.setdefault("preprocess", None)   
    st.session_state.setdefault("results", {})        


def get_dataset() -> Dataset | None:
    return st.session_state.get("dataset")


def get_preprocess() -> PreprocessResult | None:
    return st.session_state.get("preprocess")


def save_result(result: MethodResult) -> None:
    
    st.session_state["results"][result.method] = result


def get_results() -> dict[str, MethodResult]:
    return st.session_state.get("results", {})


def fmt_metric(value, fmt: str = "{:.4f}") -> str:
    
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return fmt.format(value)


def require_preprocess() -> PreprocessResult | None:
    
    pre = get_preprocess()
    if pre is None:
        st.info("Спочатку оберіть набір даних і натисніть «Застосувати препроцесинг» "
                "на вкладці «Дані».")
        return None
    return pre
