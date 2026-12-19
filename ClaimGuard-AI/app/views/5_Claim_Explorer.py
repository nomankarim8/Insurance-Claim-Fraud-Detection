import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import ui
from utils import C
from src.data import load_raw

ui.setup("Claim Explorer", "Filterable historical claim profile")
df = load_raw()

col1, col2, col3 = st.columns(3)
areas = ["All"] + sorted(df["AccidentArea"].dropna().unique())
policies = ["All"] + sorted(df["PolicyType"].dropna().unique())
vehicles = ["All"] + sorted(df["VehicleCategory"].dropna().unique())
area = col1.selectbox("Accident area", areas)
policy = col2.selectbox("Policy type", policies)
vehicle = col3.selectbox("Vehicle category", vehicles)
filtered = df.copy()
if area != "All":
    filtered = filtered[filtered["AccidentArea"] == area]
if policy != "All":
    filtered = filtered[filtered["PolicyType"] == policy]
if vehicle != "All":
    filtered = filtered[filtered["VehicleCategory"] == vehicle]

a, b, c = st.columns(3)
a.metric("Filtered claims", f"{len(filtered):,}")
b.metric("Fraud cases", f"{int(filtered['FraudFound_P'].sum()):,}")
c.metric("Fraud rate", f"{filtered['FraudFound_P'].mean()*100:.2f}%")

left, right = st.columns(2)
with left:
    fig = px.histogram(filtered, x="Age", color="FraudFound_P", barmode="overlay",
                       color_discrete_map={0:"#38bdf8",1:"#f87171"})
    fig.update_layout(height=350, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#cfe0d4"))
    st.plotly_chart(fig, width="stretch")
with right:
    cross = filtered.groupby(["VehicleCategory","FraudFound_P"]).size().reset_index(name="count")
    fig = px.bar(cross, x="VehicleCategory", y="count", color="FraudFound_P", barmode="group",
                 color_discrete_map={0:"#38bdf8",1:"#f87171"})
    fig.update_layout(height=350, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#cfe0d4"))
    st.plotly_chart(fig, width="stretch")
