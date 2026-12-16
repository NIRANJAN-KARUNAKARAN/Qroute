"""Provider status, incidents (manual test input only unless a provider exists), re-routing."""
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from components.api_client import api
from components.common import footer, header
from components.map.route_map import build_route_map

header("Live Monitoring")
status, err = api("GET", "/system/status", timeout=10)
if err:
    st.error(err)
    st.stop()
p = status["provider"]
(st.success if p["available"] else st.error)(f"Traffic provider '{p['name']}': {p['message']}")
st.caption(f"Last provider update: {p['last_update'] or 'never'}")

incidents, _ = api("GET", "/incidents", timeout=30)
st.subheader("Incidents")
if incidents:
    df = pd.DataFrame([{k: i[k] for k in ("incident_id", "kind", "origin", "source", "reported_at", "speed_kmh",
                                          "radius_m", "description")} for i in incidents])
    st.dataframe(df, hide_index=True, use_container_width=True)
    gone = st.selectbox("Remove incident", [""] + [i["incident_id"] for i in incidents])
    if gone and st.button("Remove"):
        api("DELETE", f"/incidents/{gone}")
        st.rerun()
else:
    st.info("No incidents received or entered.")

last = st.session_state.get("last")
st.subheader("Manual incident (TEST INPUT - not live traffic)")
if not last:
    st.info("Generate a route first so incidents can be checked against it.")
else:
    with st.form("incident"):
        kind = st.selectbox("Type", ["closure", "congestion", "accident"])
        c = st.columns(3)
        lat = c[0].number_input("Latitude", value=float(last["source"]["lat"]), format="%.6f")
        lon = c[1].number_input("Longitude", value=float(last["source"]["lon"]), format="%.6f")
        radius = c[2].number_input("Radius (m)", 10.0, 5000.0, 150.0)
        speed = st.number_input("Reported speed km/h (ignored for closures)", 1.0, 200.0, 10.0)
        desc = st.text_input("Description")
        if st.form_submit_button("Add manual test incident"):
            body = {"kind": kind, "location": {"lat": lat, "lon": lon}, "radius_m": radius, "description": desc,
                    "session_id": last["session_id"]}
            if kind != "closure":
                body["speed_kmh"] = speed
            _, e = api("POST", "/incidents", json=body)
            st.error(e) if e else st.rerun()
    cols = st.columns(2)
    if cols[0].button("Check current route", type="primary"):
        d, e = api("POST", f"/monitoring/{last['session_id']}/check")
        st.session_state["decision"] = (d, e)
    if cols[1].button("Force re-route now"):
        d, e = api("POST", f"/reroute/{last['session_id']}")
        st.session_state["decision"] = (d, e)
    d, e = st.session_state.get("decision", (None, None))
    if e:
        st.error(e)
    if d:
        st.write(f"**{d['action']}** - {d['reason']}  (response {d['response_time_ms']:.0f} ms, "
                 f"checked {d['checked_at']})")
        if d["action"] == "rerouted":
            last.update(routes=d["routes"], optimization=d["optimization"], recommendation=d["recommendation"])
    mon, _ = api("GET", f"/monitoring/{last['session_id']}")
    if mon and mon["reroute_log"]:
        st.subheader("Re-route log")
        st.dataframe(pd.DataFrame(mon["reroute_log"]), hide_index=True, use_container_width=True)
    st_folium(build_route_map(last["routes"], last["recommendation"]["route_id"], last["source"],
                              last["destination"], incidents or []), height=420, use_container_width=True,
              returned_objects=[], key="mon_map")
footer()
