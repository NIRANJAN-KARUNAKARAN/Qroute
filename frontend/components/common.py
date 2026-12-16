"""Shared page chrome."""
import streamlit as st

NOTICE = "Travel times are static estimates from OpenStreetMap data, not live or measured traffic."
ATTRIBUTION = "Map data © OpenStreetMap contributors (ODbL)."


def header(title: str) -> None:
    st.set_page_config(page_title=f"Q-Route - {title}", layout="wide")
    st.title(title)


def need_result():
    last = st.session_state.get("last")
    if not last:
        st.info("No route has been generated yet. Use **Route Planner** first.")
        st.stop()
    return last


def footer() -> None:
    st.caption(ATTRIBUTION)
