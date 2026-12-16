"""Q-Route home dashboard. Run: streamlit run frontend/streamlit_app.py"""
import streamlit as st

from components.api_client import BACKEND, api
from components.common import footer, header

header("Q-Route")
st.write("Quantum-inspired, self-adaptive, multi-objective traffic route optimization for Indian roads. "
         "Routes come from OpenStreetMap road graphs; candidates are ranked by a Quantum-Inspired Evolutionary "
         "Algorithm (QIEA) and compared with classical baselines.")
status, err = api("GET", "/system/status", timeout=10)
st.subheader("System status")
if err:
    st.error(err)
else:
    c = st.columns(4)
    c[0].metric("Backend", "online")
    c[1].metric("Traffic model", "trained" if status["model_available"] else "not trained")
    c[2].metric("Live traffic", "available" if status["live_traffic"] else "unavailable")
    c[3].metric("Active test incidents", status["active_incidents"])
    st.info(status["provider"]["message"])
    if not status["model_available"]:
        st.warning("Prediction data unavailable: import a real traffic dataset and train a model (README).")
st.caption(f"Backend: {BACKEND}")
st.subheader("Modules")
st.markdown("""
- **Route Planner** - choose source/destination, generate routes on the real OSM network
- **Route Comparison** - objectives, QIEA ranking, recommendation and trade-offs
- **Traffic Prediction** - 2-hour forecasts from your trained model
- **Live Monitoring** - provider status, incidents, re-routing
- **Analytics** - model error, QIEA vs baselines, timings
""")
footer()
