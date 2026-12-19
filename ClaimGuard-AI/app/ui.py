import streamlit as st

CSS = """
<style>
:root { --g:#38bdf8; --lime:#22d3ee; --ink:#e8f1f8; --muted:#91a8ba; --line:#183247; --surf:#0d1b2a; --bg:#07111f; }
.stApp { background: radial-gradient(900px 500px at 88% -8%, rgba(56,189,248,.12), transparent 60%), radial-gradient(700px 420px at -5% 35%, rgba(34,211,238,.06), transparent 60%), var(--bg); }
.block-container { max-width:1240px; padding-top:2rem; padding-bottom:3rem; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility:hidden; height:0; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0a1726,#07111f); border-right:1px solid var(--line); }
[data-testid="stSidebarNav"] a { border-radius:10px; margin:2px 8px; }
[data-testid="stSidebarNav"] a[aria-current="page"] { background:rgba(56,189,248,.12); box-shadow:inset 2px 0 var(--g); }
.brand { display:flex;align-items:center;gap:10px;padding:6px 6px 16px }.brand b{display:block}.brand span{color:var(--muted);font-size:.72rem;text-transform:uppercase;letter-spacing:.12em}
.hero{position:relative;overflow:hidden;border:1px solid rgba(56,189,248,.22);border-radius:24px;padding:42px 46px;margin-bottom:24px;background:radial-gradient(520px 300px at 82% 40%,rgba(56,189,248,.16),transparent 65%),linear-gradient(135deg,#0d1b2a,#091522)}
.hero:before{content:"";position:absolute;inset:0;background-image:linear-gradient(rgba(255,255,255,.035) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.035) 1px,transparent 1px);background-size:44px 44px}
.hero .txt{position:relative;max-width:760px}.eyebrow{color:var(--g);font-size:.72rem;letter-spacing:.16em;text-transform:uppercase}.hero h1{font-size:2.65rem;margin:10px 0 14px}.hero p{color:#b0c1b5;font-size:1.02rem;max-width:720px}.pill{display:inline-block;padding:5px 12px;border:1px solid rgba(56,189,248,.25);border-radius:999px;color:#bae6fd;background:rgba(56,189,248,.08);font-size:.76rem;margin:4px 6px 0 0}
.pagehead{display:flex;align-items:center;gap:16px;border-bottom:1px solid var(--line);padding-bottom:16px;margin-bottom:18px}.pagehead .ic{width:46px;height:46px;border-radius:13px;background:linear-gradient(135deg,var(--g),var(--lime));display:flex;align-items:center;justify-content:center;color:#07111f}.pagehead h1{margin:0!important;font-size:1.7rem!important}.pagehead span{color:var(--muted)}
.card,.stat,.verdict{background:linear-gradient(180deg,rgba(255,255,255,.04),rgba(255,255,255,.015));border:1px solid var(--line);border-radius:18px;padding:18px 20px}.card h4{margin:8px 0 5px}.card p{color:var(--muted);margin:0}.stat .v{font-size:2rem;font-weight:800}.stat .l{color:var(--muted);margin-top:5px}
.flow{display:grid;grid-template-columns:repeat(6,1fr);gap:10px}.step{border:1px solid var(--line);background:var(--surf);border-radius:14px;padding:14px}.step .n{color:var(--g);font-size:.72rem}.step b{display:block;margin:7px 0 3px}.step div:last-child{color:var(--muted);font-size:.82rem}
.verdict{border-left:4px solid var(--c);min-height:170px}.verdict .big{font-size:2.1rem;font-weight:800;margin:8px 0}.verdict .sub{color:#b4c7ba}
.notice{border:1px solid rgba(251,191,36,.35);border-radius:13px;padding:13px 16px;background:rgba(251,191,36,.07);color:#fde7b0;margin:10px 0}
.stTabs [data-baseweb="tab-list"]{border-bottom:1px solid var(--line)}.stTabs [aria-selected="true"]{color:var(--g)!important}
div[data-testid="stMetric"]{background:linear-gradient(180deg,rgba(255,255,255,.04),rgba(255,255,255,.015));border:1px solid var(--line);border-radius:16px;padding:14px 18px}
.stButton button,.stDownloadButton button{border-radius:12px;border:1px solid var(--line);background:var(--surf);font-weight:600}.stButton button:hover,.stDownloadButton button:hover{border-color:var(--g);color:var(--g)}
.footer{text-align:center;color:#657a6d;border-top:1px solid var(--line);padding-top:18px;margin-top:40px;font-size:.78rem}
@media(max-width:900px){.flow{grid-template-columns:repeat(2,1fr)}.hero h1{font-size:2rem}.hero{padding:32px}}
</style>
"""

def setup(title, subtitle=""):
    st.set_page_config(page_title=f"{title} - ClaimGuard AI", page_icon=":material/security:", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f"<div class='pagehead'><div class='ic'>CG</div><div><h1>{title}</h1><span>{subtitle}</span></div></div>", unsafe_allow_html=True)

def hero():
    st.markdown("""<div class="hero"><div class="txt"><div class="eyebrow">Insurance claim screening</div>
<h1>ClaimGuard <span style="color:#38bdf8">AI</span></h1>
<p>An explainable, calibrated, uncertainty-aware research prototype for estimating fraud risk in historical vehicle insurance claims.</p>
<span class="pill">Human review</span><span class="pill">Calibrated probability</span><span class="pill">Conformal set</span><span class="pill">OOD check</span></div></div>""", unsafe_allow_html=True)

def stat(value, label):
    return f"<div class='stat'><div class='v'>{value}</div><div class='l'>{label}</div></div>"

def footer():
    st.markdown("<div class='footer'>ClaimGuard AI | Research prototype | A risk screen, not proof of fraud</div>", unsafe_allow_html=True)
