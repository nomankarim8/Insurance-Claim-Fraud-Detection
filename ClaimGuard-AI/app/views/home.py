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

ui.setup("ClaimGuard AI", "Historical claim risk screening")
ui.hero()

summary = json.loads((C.RESULTS_DIR / "dataset_summary.json").read_text())
final = json.loads((C.RESULTS_DIR / "final_test_results.json").read_text())
c = st.columns(4)
c[0].markdown(ui.stat(f"{summary['rows']:,}", "verified claims"), unsafe_allow_html=True)
c[1].markdown(ui.stat(f"{summary['fraud_percentage']:.2f}%", "fraud observations"), unsafe_allow_html=True)
c[2].markdown(ui.stat(f"{final['accuracy']*100:.2f}%", "held-out accuracy"), unsafe_allow_html=True)
c[3].markdown(ui.stat(f"{final['pr_auc']:.4f}", "held-out PR-AUC"), unsafe_allow_html=True)

st.markdown("#### Complete claim-analysis workflow")
st.markdown("""<div class='flow'>
<div class='step'><div class='n'>01</div><b>Receive Claim</b><div>Verify input fields</div></div>
<div class='step'><div class='n'>02</div><b>Validate Data</b><div>Check schema and values</div></div>
<div class='step'><div class='n'>03</div><b>Process Features</b><div>Impute and encode</div></div>
<div class='step'><div class='n'>04</div><b>Calibrate</b><div>Estimate fraud probability</div></div>
<div class='step'><div class='n'>05</div><b>Assess</b><div>Conformal and OOD checks</div></div>
<div class='step'><div class='n'>06</div><b>Review</b><div>Recommend human review</div></div>
</div>""", unsafe_allow_html=True)

left, right = st.columns(2)
with left:
    dist = pd.read_csv(C.RESULTS_DIR / "class_distribution.csv")
    fig = px.pie(dist, names="class", values="count", hole=.68,
                 color="class", color_discrete_map={"Legitimate":"#38bdf8","Fraud":"#f87171"})
    fig.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#cfe0d4"), legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
with right:
    st.markdown("#### Research reliability")
    st.markdown(f"""<div class='card'><h4>Held-out test evidence</h4>
<p>Recall: <b>{final['recall']:.3f}</b>; F1: <b>{final['f1']:.3f}</b>; ROC-AUC: <b>{final['roc_auc']:.3f}</b>.
The system answers a subset conservatively and can return <b>Unknown</b> or <b>Needs Manual Review</b>.
OOD alerts: <b>{final['ood_alert_fraction']*100:.1f}%</b> of test claims.</p></div>""", unsafe_allow_html=True)
    st.markdown("""<div class='card'><h4>Important limitation</h4><p>This is a 1990s historical dataset. It is not validated on modern insurance portfolios or real fraud investigators. All results require external validation.</p></div>""", unsafe_allow_html=True)
ui.footer()
