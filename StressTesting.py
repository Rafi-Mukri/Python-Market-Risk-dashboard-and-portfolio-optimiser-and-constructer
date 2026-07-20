from __future__ import annotations

import streamlit as st

from analytics.stress_testing import DEFAULT_SCENARIOS, project_scenario_loss

st.title("Stress Testing")
st.caption("Scenario-based portfolio loss analysis for macro and market shocks.")

selected = st.multiselect("Select scenarios", list(DEFAULT_SCENARIOS.keys()))
for scenario in selected:
    loss = project_scenario_loss(0.0, DEFAULT_SCENARIOS[scenario])
    st.metric(scenario, f"{loss:.2%}")

with st.expander("Create custom scenario"):
    name = st.text_input("Scenario name")
    shock = st.number_input("Shock in decimal terms", value=0.0, format="%.4f")
    if st.button("Add scenario"):
        if name:
            DEFAULT_SCENARIOS[name] = shock
            st.success("Scenario added")
