import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import ui
from utils import C
from src.pipeline import ClaimGuardPipeline
from src.data import load_raw

ui.setup("Robustness Lab", "Controlled perturbation experiments")
pipeline = ClaimGuardPipeline()
df = load_raw()

noise = st.slider("Numerical input noise (standard-deviation fraction)", 0.0, 0.20, 0.05, 0.01)
sample = df[pipeline.features].drop(columns=["RepNumber"], errors="ignore").sample(200, random_state=42)
perturbed = sample.copy()
for c in perturbed.select_dtypes(include="number"):
    if c not in ("Year", "WeekOfMonth", "WeekOfMonthClaimed"):
        std = perturbed[c].std() or 1.0
        perturbed[c] = perturbed[c] + np.random.default_rng(42).normal(0, noise * std, len(perturbed))

base = pipeline.predict(sample)
changed = pipeline.predict(perturbed)
flip = np.mean(base["selected_by_threshold"].to_numpy() != changed["selected_by_threshold"].to_numpy())
a, b, c = st.columns(3)
a.metric("Prediction flip rate", f"{flip:.1%}")
b.metric("Mean probability change", f"{np.mean(np.abs(base['fraud_probability'] - changed['fraud_probability'])):.3f}")
c.metric("Additional OOD alerts", int(changed["ood_flag"].sum() - base["ood_flag"].sum()))

fig = go.Figure()
fig.add_trace(go.Histogram(x=base["fraud_probability"], name="Original", opacity=.55, marker_color="#0ea5e9"))
fig.add_trace(go.Histogram(x=changed["fraud_probability"], name="Perturbed", opacity=.55, marker_color="#38bdf8"))
fig.update_layout(barmode="overlay", height=380, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                  font=dict(color="#cfe0d4"), title="Calibrated probability distributions")
st.plotly_chart(fig, width="stretch")
st.caption("Synthetic perturbations are applied only to validation-style demonstration samples. They are not labelled real-world test outcomes.")
