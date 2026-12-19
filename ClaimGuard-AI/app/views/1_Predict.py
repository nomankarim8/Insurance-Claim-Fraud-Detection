import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import ui
from utils import C
from src.pipeline import ClaimGuardPipeline, InputError
from src.data import load_raw

ui.setup("Predict", "Single-claim fraud-risk screening")

try:
    pipeline = ClaimGuardPipeline()
except Exception as exc:
    st.error(f"Model artifact unavailable: {exc}")
    st.stop()

df = load_raw()
features = pipeline.features
st.markdown("<div class='notice'>The prediction is a risk screen for human investigation, never proof that a person committed fraud.</div>", unsafe_allow_html=True)

with st.form("claim_form"):
    values = {}
    numeric = df[features].select_dtypes(include="number").columns.tolist()
    categorical = [c for c in features if c not in numeric]
    st.markdown("#### Claim details")
    cols = st.columns(3)
    for i, c in enumerate(features):
        col = cols[i % 3]
        if c in numeric:
            vals = df[c].dropna()
            values[c] = col.number_input(c, value=float(vals.median()), min_value=float(vals.min()), max_value=float(vals.max()))
        else:
            options = sorted(df[c].dropna().astype(str).unique().tolist())
            values[c] = col.selectbox(c, options)
    submitted = st.form_submit_button("Analyze claim")

if submitted:
    X = pd.DataFrame([values])
    try:
        out = pipeline.predict(X).iloc[0]
        color = "#34d399" if out["risk_decision"] == "Low Risk" else "#fbbf24" if "Review" in out["risk_decision"] or "Risk" in out["risk_decision"] else "#f87171"
        st.markdown(f"<div class='verdict' style='--c:{color}'><div class='eyebrow'>System outcome</div><div class='big'>{out['risk_decision']}</div>"
                    f"<div class='sub'>Calibrated fraud probability: <b>{out['fraud_probability']:.1%}</b>. Conformal set: <b>{out['conformal_set']}</b>. "
                    f"{'Out-of-distribution alert.' if bool(out['ood_flag']) else 'Within the broad training-data distribution.'}</div></div>", unsafe_allow_html=True)
        a, b, c = st.columns(3)
        a.metric("Fraud probability", f"{out['fraud_probability']:.1%}")
        b.metric("Legitimate probability", f"{out['legitimate_probability']:.1%}")
        c.metric("Decision threshold", f"{out['threshold']:.3f}")
        st.info("Recommended action: route to trained investigators for verification. Do not use this output alone for denial or adverse action.")
    except InputError as exc:
        st.error(str(exc))
