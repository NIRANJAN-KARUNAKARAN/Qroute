"""Route planner: place names or coordinates, real OSM map, optimisation."""
import re

import streamlit as st
from streamlit_folium import st_folium

from components.api_client import api
from components.common import footer, header
from components.map.route_map import base_map, build_route_map

header("Route Planner")
NAMES = {"time": "Travel time", "distance": "Distance", "risk": "Risk", "reliability": "Reliability",
         "emissions": "Emissions"}
COORD = re.compile(r"^\s*(-?\d+(\.\d+)?)\s*[,; ]\s*(-?\d+(\.\d+)?)\s*$")


def point(text: str):
    m = COORD.match(text or "")
    return {"lat": float(m[1]), "lon": float(m[3])} if m else None


left, right = st.columns([2, 3])
with right:
    pick = st.radio("Map click sets", ["Nothing", "Source", "Destination"], horizontal=True)
    last = st.session_state.get("last")
    if last:
        fmap = build_route_map(last["routes"], last["recommendation"]["route_id"], last["source"], last["destination"])
    else:
        fmap = base_map()
        for key, color in (("src", "green"), ("dst", "red")):
            p = point(st.session_state.get(key, ""))
            if p:
                import folium
                folium.Marker([p["lat"], p["lon"]], icon=folium.Icon(color=color)).add_to(fmap)
    out = st_folium(fmap, height=560, use_container_width=True, returned_objects=["last_clicked"], key="planner_map")
    click = out.get("last_clicked") if out else None
    if click and pick != "Nothing" and st.session_state.get("applied_click") != (click["lat"], click["lng"], pick):
        st.session_state["src" if pick == "Source" else "dst"] = f'{click["lat"]:.6f}, {click["lng"]:.6f}'
        st.session_state["applied_click"] = (click["lat"], click["lng"], pick)
        st.rerun()

with left:
    src = st.text_input("Source (place in India, or lat, lon)", key="src", placeholder="e.g. Connaught Place, New Delhi")
    dst = st.text_input("Destination", key="dst", placeholder="e.g. India Gate, New Delhi")
    k = st.slider("Candidate routes", 1, 6, 3)
    st.caption("Objective preferences (0 ignores; objectives without real data are excluded automatically)")
    weights = {n: st.slider(label, 0.0, 10.0, 1.0, 0.5, key=f"w_{n}") for n, label in NAMES.items()}
    seed = st.number_input("Random seed", 0, 10**6, 42)
    if st.button("Generate and optimize", type="primary", disabled=not (src and dst)):
        body = {"k": k, "options": {"seed": int(seed), "weights": weights}}
        for key, text, name in (("source", src, "source"), ("destination", dst, "destination")):
            p = point(text)
            body[key if p else f"{name}_place"] = p or text
        with st.spinner("Loading OpenStreetMap roads and optimizing (first run downloads data)..."):
            data, err = api("POST", "/routes/optimize", json=body)
        if err:
            st.error(err)
        else:
            st.session_state["last"] = data
            st.rerun()
    last = st.session_state.get("last")
    if last:
        rec = last["recommendation"]
        r = next(x for x in last["routes"] if x["route_id"] == rec["route_id"])
        st.success(f"Recommended: {rec['route_id']} - {r['distance_km']:.2f} km, "
                   f"{r['estimated_travel_time_minutes']:.1f} min (estimate)")
        st.caption(last["data_notice"] + " See **Route Comparison** for details.")
footer()
