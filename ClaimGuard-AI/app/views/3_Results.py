import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import ui
from utils import C

ui.setup("Results", "Research dashboard from actual experiment outputs")

tabs = st.tabs(["Model Comparison", "Classification", "Calibration", "Conformal & OOD", "Fairness", "Robustness", "Final Test"])
with tabs[0]:
    st.dataframe(pd.read_csv(C.RESULTS_DIR / "model_comparison.csv"), width="stretch")
    mc = pd.read_csv(C.RESULTS_DIR / "model_comparison.csv").sort_values("cv_pr_auc_mean")
    fig = px.bar(mc, x="cv_pr_auc_mean", y="model", orientation="h", color="cv_pr_auc_mean", color_continuous_scale=["#60a5fa","#34d399"])
    fig.update_layout(height=380, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#cfe0d4"))
    st.plotly_chart(fig, width="stretch")
with tabs[1]:
    st.image(str(C.FIG_DIR / "final_confusion_matrix.png"))
    st.image(str(C.FIG_DIR / "precision_recall_curve.png"))
    st.image(str(C.FIG_DIR / "roc_curve.png"))
with tabs[2]:
    st.dataframe(pd.read_csv(C.RESULTS_DIR / "calibration_metrics.csv"), width="stretch")
    st.dataframe(pd.read_csv(C.RESULTS_DIR / "threshold_selection.csv"), width="stretch")
with tabs[3]:
    c = st.columns(2)
    c[0].dataframe(pd.read_csv(C.RESULTS_DIR / "conformal_results.csv").head(), width="stretch")
    c[1].dataframe(pd.read_csv(C.RESULTS_DIR / "ood_results.csv").head(), width="stretch")
with tabs[4]:
    st.dataframe(pd.read_csv(C.RESULTS_DIR / "fairness_audit.csv"), width="stretch")
    st.caption("Protected attributes are used only for post-hoc fairness auditing, not as production features.")
with tabs[5]:
    rr = pd.read_csv(C.RESULTS_DIR / "robustness_results.csv")
    fig = px.line(rr, x="noise_fraction", y=["prediction_flip_rate","ood_alert_fraction"], markers=True)
    fig.update_layout(height=380, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#cfe0d4"))
    st.plotly_chart(fig, width="stretch")
with tabs[6]:
    ft = json.loads((C.RESULTS_DIR / "final_test_results.json").read_text())
    st.json(ft)
