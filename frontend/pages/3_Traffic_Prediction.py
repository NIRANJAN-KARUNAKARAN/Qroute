"""Two-hour predictions from the trained Part 1 model."""
import pandas as pd
import streamlit as st

from components.api_client import api
from components.common import footer, header

header("Traffic Prediction")
info, err = api("GET", "/predictions/info", timeout=30)
if err:
    st.error(err)
    st.stop()
if not info["available"]:
    st.warning("Data unavailable: no trained traffic model. Import a real dataset and train (see README).")
else:
    m = info["model"]
    st.write(f"Model **{m['version']}** | target: `{m['target']}` | horizons (min): {m['horizons_minutes']} | "
             f"sampling step: {m['step_minutes']} min | roads: {len(m['roads'])}")
    st.write(f"Training data: `{m['training_data']}` | range (UTC): {m['data_range_utc'][0]} to {m['data_range_utc'][1]}")
st.subheader("Historical data available")
if info["datasets"]:
    st.dataframe(pd.DataFrame(info["datasets"]), hide_index=True, use_container_width=True)
else:
    st.info("No processed dataset found.")
if info["available"] and info["datasets"]:
    f = st.selectbox("History file to forecast from", [d["file"] for d in info["datasets"]])
    if st.button("Forecast"):
        data, err = api("GET", "/predictions", params={"history_file": f})
        if err:
            st.error(err)
        else:
            st.dataframe(pd.DataFrame(data), hide_index=True, use_container_width=True)
            st.warning("Forecasts start at the last observation in the file (`forecast_origin`); they are not live.")
footer()
