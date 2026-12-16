"""Compare routes, objectives, QIEA ranking and trade-offs."""
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from components.common import footer, header, need_result
from components.map.route_map import build_route_map

header("Route Comparison")
last = need_result()
rec = last["recommendation"]
opt = last["optimization"]
st.caption(last["data_notice"])
st_folium(build_route_map(last["routes"], rec["route_id"], last["source"], last["destination"]), height=420,
          use_container_width=True, returned_objects=[], key="cmp_map")

st.subheader("Ranking and objective values")
rows = []
for rr in rec["ranking"]:
    row = {"rank": rr["rank"], "route": rr["route_id"] + (" (recommended)" if rr["route_id"] == rec["route_id"] else ""),
           "pareto front": rr["pareto_rank"], "tchebycheff": round(rr["tchebycheff"], 4)}
    for name, v in rr["values"].items():
        row[name] = f'{v["value"]:.2f} {v["unit"]} [{v["kind"]}]' if v["value"] is not None else "unavailable"
    rows.append(row)
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
if rec["excluded_objectives"]:
    for n, why in rec["excluded_objectives"].items():
        st.warning(f"Objective **{n}** not used: {why}")

st.subheader("Why this route")
for line in rec["explanation"]:
    st.markdown(f"- {line}")
for c in rec["caveats"]:
    st.caption(c)

st.subheader("Normalised cost per objective (0 = best, 1 = worst)")
st.bar_chart(pd.DataFrame({r["route_id"]: r["normalized_cost"] for r in rec["ranking"]}).T)

st.subheader("Trade-offs against the recommended route")
for t in rec["tradeoffs"]:
    st.markdown(f"**{t['route_id']}** - better in: {', '.join(t['better_in']) or 'nothing'}; "
                f"worse in: {', '.join(t['worse_in']) or 'nothing'}")
    st.json(t["differences"], expanded=False)

with st.expander("QIEA details and baselines"):
    q = opt["qiea"]
    st.write(f"Stop reason: {q['stop_reason']} | generations: {q['generations_run']} | evaluations: "
             f"{q['evaluations']} | qubits: {q['n_qubits']} | time: {q['elapsed_ms']:.1f} ms")
    st.write("Final measurement probabilities", q["final_probabilities"])
    st.line_chart(pd.DataFrame(q["history"]).set_index("generation")[["mean_bit_certainty"]])
    st.write({k: {"best": v["best_route_id"], "evaluations": v["evaluations"], "ms": round(v["elapsed_ms"], 2)}
              for k, v in opt["baselines"].items()})
    st.caption(opt["fitness"])
st.divider()
pref = st.expander("Change preferences (re-run on the same routes)")
with pref:
    from components.api_client import api
    names = opt["objectives"]["active"]
    w = {n: st.slider(n, 0.0, 10.0, float(round(opt["objectives"]["weights"][n] * 10, 1)), 0.5, key=f"pw_{n}")
         for n in names}
    if st.button("Re-rank"):
        data, err = api("POST", "/routes/recommend", json={"session_id": last["session_id"], "weights": w})
        if err:
            st.error(err)
        else:
            last["recommendation"] = data
            st.rerun()
footer()
