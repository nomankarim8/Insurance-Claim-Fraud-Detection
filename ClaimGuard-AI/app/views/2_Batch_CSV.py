import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import ui
from utils import C
from src.pipeline import ClaimGuardPipeline, InputError

ui.setup("Batch CSV", "Multi-claim inference")
pipeline = ClaimGuardPipeline()

template = pd.read_csv(C.DATA_RAW / "fraud_oracle.csv", nrows=20)[pipeline.features]
st.download_button("Download example input CSV", template.to_csv(index=False), "claimguard_template.csv", "text/csv")
uploaded = st.file_uploader("Upload claims CSV", type=["csv"])

if uploaded:
    batch = pd.read_csv(uploaded)
    try:
        result = pipeline.predict(batch)
        combined = batch.copy()
        combined = pd.concat([combined, result], axis=1)
        st.success(f"Processed {len(combined)} claims.")
        a, b, c = st.columns(3)
        a.metric("Fraud-risk predictions", int(result["selected_by_threshold"].sum()))
        b.metric("Manual review", int((result["risk_decision"] == "Needs Manual Review").sum()))
        c.metric("Unknown / OOD", int(result["ood_flag"].sum()))
        fig = px.histogram(result, x="fraud_probability", nbins=30, color_discrete_sequence=["#34d399"])
        fig.update_layout(height=350, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#cfe0d4"))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(combined, width="stretch")
        st.download_button("Download prediction results", combined.to_csv(index=False), "claimguard_predictions.csv", "text/csv")
    except (InputError, ValueError) as exc:
        st.error(str(exc))
