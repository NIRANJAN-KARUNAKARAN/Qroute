"""Evaluation results only; anything not evaluated says so."""
import pandas as pd
import streamlit as st

from components.api_client import api
from components.common import footer, header

header("Analytics")
a, err = api("GET", "/analytics", timeout=30)
if err:
    st.error(err)
    st.stop()

st.subheader("Prediction accuracy (chronological test split)")
if a["prediction"]:
    p = a["prediction"]
    st.caption(f"Model {p['version']} | target {p['target']} | data {p['data_range_utc'][0]} to {p['data_range_utc'][1]}")
    st.dataframe(pd.DataFrame([{"horizon_min": h, **{f"model_{k}": v for k, v in m["test"].items()},
                                **{f"persistence_{k}": v for k, v in m["test_persistence_baseline"].items()}}
                               for h, m in p["metrics"].items()]), hide_index=True)
else:
    st.info("Not evaluated yet")

st.subheader("QIEA vs classical baselines")
b = a["benchmark"]
if b:
    st.caption(f"{b['n_routes']} routes, objectives {b['objectives']}, {len(b['seeds'])} seeds, population "
               f"{b['population']}, generations {b['generations']}. Exhaustive optimum: {b['exhaustive_optimum_route_id']}")
    st.dataframe(pd.DataFrame(b["algorithms"]), hide_index=True)
    st.caption(b["note"])
else:
    st.info("Not evaluated yet")
last = st.session_state.get("last")
if last and st.button("Run benchmark on current routes"):
    _, e = api("POST", "/optimizer/benchmark", json={"session_id": last["session_id"], "n_seeds": 30})
    st.error(e) if e else st.rerun()

st.subheader("Route feasibility, route times and optimization time")
if a["optimization_runs"]:
    st.dataframe(pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, dict)} for r in a["optimization_runs"]]),
                 hide_index=True)
    st.write("Latest run route times (min, estimated):", a["optimization_runs"][-1]["route_times_min"])
else:
    st.info("Not evaluated yet")

st.subheader("Re-routing response time")
st.write(a["reroute_response_ms"] if a["reroute_response_ms"] else "Not evaluated yet")
st.subheader("Datasets")
st.dataframe(pd.DataFrame(a["datasets"]), hide_index=True) if a["datasets"] else st.info("No dataset imported")
footer()
