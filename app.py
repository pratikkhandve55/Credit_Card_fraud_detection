import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import time

#  Page config 
st.set_page_config(
    page_title="FraudShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

#  Font Awesome + Custom CSS 
st.markdown("""
<link rel="stylesheet"
      href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css">

<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/*  Background  */
.stApp {
    background: #0f1117;
    color: #e2e8f0;
}

/*  Sidebar  */
[data-testid="stSidebar"] {
    background: #161b27 !important;
    border-right: 1px solid #1e2d40;
}
[data-testid="stSidebar"] * { color: #cbd5e1 !important; }

/*  Metric cards  */
.metric-card {
    background: #161b27;
    border: 1px solid #1e2d40;
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 12px;
    transition: transform 0.2s ease, border-color 0.2s ease;
}
.metric-card:hover {
    transform: translateY(-2px);
    border-color: #3b82f6;
}
.metric-card .label {
    font-size: 12px;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 6px;
}
.metric-card .value {
    font-size: 28px;
    font-weight: 700;
    color: #f1f5f9;
}
.metric-card .icon {
    float: right;
    font-size: 22px;
    margin-top: -30px;
}

/*  Result banner  */
.result-fraud {
    background: linear-gradient(135deg, #3b0a0a, #7f1d1d);
    border: 1px solid #ef4444;
    border-radius: 16px;
    padding: 28px 32px;
    text-align: center;
    animation: pulse-red 2s infinite;
}
.result-safe {
    background: linear-gradient(135deg, #052e16, #14532d);
    border: 1px solid #22c55e;
    border-radius: 16px;
    padding: 28px 32px;
    text-align: center;
}
@keyframes pulse-red {
    0%, 100% { box-shadow: 0 0 0 0 rgba(239,68,68,0.3); }
    50%       { box-shadow: 0 0 20px 6px rgba(239,68,68,0.15); }
}

/*  Section headers  */
.section-header {
    font-size: 13px;
    font-weight: 600;
    color: #3b82f6;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin: 24px 0 12px;
    padding-bottom: 6px;
    border-bottom: 1px solid #1e2d40;
}

/*  Risk badge  */
.badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.5px;
}
.badge-critical { background:#450a0a; color:#fca5a5; border:1px solid #ef4444; }
.badge-high     { background:#431407; color:#fdba74; border:1px solid #f97316; }
.badge-medium   { background:#422006; color:#fde68a; border:1px solid #f59e0b; }
.badge-low      { background:#052e16; color:#86efac; border:1px solid #22c55e; }

/*  Gauge container  */
.gauge-wrap {
    background: #161b27;
    border: 1px solid #1e2d40;
    border-radius: 16px;
    padding: 16px;
}

/*  Table  */
.log-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}
.log-table th {
    background: #1e2d40;
    color: #94a3b8;
    padding: 10px 14px;
    text-align: left;
    font-weight: 500;
    text-transform: uppercase;
    font-size: 11px;
    letter-spacing: 0.8px;
}
.log-table td {
    padding: 10px 14px;
    border-bottom: 1px solid #1e2d40;
    color: #cbd5e1;
}
.log-table tr:hover td { background: #1e2d40; }

/*  Streamlit overrides  */
div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] select {
    background: #1e2d40 !important;
    border: 1px solid #2d3f55 !important;
    border-radius: 8px !important;
    color: #f1f5f9 !important;
}
.stButton > button {
    background: linear-gradient(135deg, #1d4ed8, #3b82f6) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 12px 28px !important;
    font-weight: 600 !important;
    font-size: 15px !important;
    width: 100% !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.88 !important; }
div[data-testid="stExpander"] {
    background: #161b27 !important;
    border: 1px solid #1e2d40 !important;
    border-radius: 12px !important;
}
</style>
""", unsafe_allow_html=True)


#  Load model 
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('fraud_detection_ann.h5')

model = load_model()
THRESHOLD = 0.45   # your optimal threshold from Phase 3


#  Session state for transaction log 
if 'tx_log' not in st.session_state:
    st.session_state.tx_log = []


#  Helper functions 
def get_risk(prob):
    if prob >= 0.80: return 'CRITICAL', 'badge-critical', '#ef4444'
    if prob >= 0.50: return 'HIGH',     'badge-high',     '#f97316'
    if prob >= 0.30: return 'MEDIUM',   'badge-medium',   '#f59e0b'
    return                  'LOW',      'badge-low',       '#22c55e'

def make_gauge(prob):
    color = '#ef4444' if prob >= 0.5 else '#22c55e'
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob * 100, 1),
        number={'suffix': '%', 'font': {'size': 36, 'color': '#f1f5f9'}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': '#64748b',
                     'tickfont': {'color': '#64748b', 'size': 11}},
            'bar':  {'color': color, 'thickness': 0.25},
            'bgcolor': '#1e2d40',
            'bordercolor': '#2d3f55',
            'steps': [
                {'range': [0,  30],  'color': '#052e16'},
                {'range': [30, 50],  'color': '#1c1917'},
                {'range': [50, 80],  'color': '#431407'},
                {'range': [80, 100], 'color': '#450a0a'},
            ],
            'threshold': {
                'line': {'color': '#facc15', 'width': 3},
                'thickness': 0.85,
                'value': THRESHOLD * 100
            }
        }
    ))
    fig.update_layout(
        height=240,
        margin=dict(l=20, r=20, t=30, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='#94a3b8'
    )
    return fig

def make_feature_bar(features_array):
    labels = [f'V{i}' for i in range(1, 28)] + ['Amount', 'Time']
    vals   = features_array[:29]
    colors = ['#ef4444' if abs(v) > 1.5 else '#3b82f6' for v in vals]
    fig = go.Figure(go.Bar(
        x=labels, y=vals,
        marker_color=colors,
        hovertemplate='%{x}: %{y:.3f}<extra></extra>'
    ))
    fig.update_layout(
        height=220,
        margin=dict(l=10, r=10, t=10, b=30),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='#94a3b8',
        xaxis=dict(showgrid=False, tickfont=dict(size=10)),
        yaxis=dict(showgrid=True, gridcolor='#1e2d40')
    )
    return fig



#  SIDEBAR

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 16px 0 24px'>
        <i class='fa-solid fa-shield-halved'
           style='font-size:44px; color:#3b82f6'></i>
        <h2 style='color:#f1f5f9; margin:10px 0 2px; font-size:20px'>
            FraudShield AI</h2>
        <p style='color:#64748b; font-size:12px; margin:0'>
            ANN-Powered Detection System</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='section-header'>"
                "<i class='fa-solid fa-sliders'></i>&nbsp; Detection Settings"
                "</div>", unsafe_allow_html=True)

    threshold_ui = st.slider(
        "Alert threshold", 0.10, 0.90,
        float(THRESHOLD), 0.01,
        help="Probability above which a transaction is flagged as fraud"
    )
    THRESHOLD = threshold_ui

    st.markdown("<div class='section-header'>"
                "<i class='fa-solid fa-circle-info'></i>&nbsp; Model Info"
                "</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class='metric-card' style='margin-bottom:8px'>
        <div class='label'>Architecture</div>
        <div style='color:#93c5fd; font-size:14px; font-weight:500'>
            3-layer ANN + Dropout</div>
    </div>
    <div class='metric-card' style='margin-bottom:8px'>
        <div class='label'>AUC-ROC</div>
        <div style='color:#86efac; font-size:20px; font-weight:700'>0.9758</div>
    </div>
    <div class='metric-card'>
        <div class='label'>F1 Score</div>
        <div style='color:#86efac; font-size:20px; font-weight:700'>0.8241</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='section-header'>"
                "<i class='fa-solid fa-book'></i>&nbsp; Quick Guide"
                "</div>", unsafe_allow_html=True)
    st.markdown("""
    <div style='color:#64748b; font-size:12px; line-height:1.8'>
        <i class='fa-solid fa-1' style='color:#3b82f6'></i>
        &nbsp;Fill transaction details<br>
        <i class='fa-solid fa-2' style='color:#3b82f6'></i>
        &nbsp;Click Analyse<br>
        <i class='fa-solid fa-3' style='color:#3b82f6'></i>
        &nbsp;Review risk score &amp; verdict<br>
        <i class='fa-solid fa-4' style='color:#3b82f6'></i>
        &nbsp;Check transaction log
    </div>
    """, unsafe_allow_html=True)



#  MAIN HEADER

st.markdown("""
<div style='display:flex; align-items:center; gap:14px; margin-bottom:6px'>
    <i class='fa-solid fa-tower-broadcast'
       style='font-size:32px; color:#3b82f6'></i>
    <div>
        <h1 style='margin:0; font-size:26px; font-weight:700; color:#f1f5f9'>
            Transaction Monitor</h1>
        <p style='margin:0; color:#64748b; font-size:13px'>
            Real-time fraud detection powered by ANN</p>
    </div>
</div>
""", unsafe_allow_html=True)

#  Top KPI row ───────────────────────────────────────────────
total   = len(st.session_state.tx_log)
flagged = sum(1 for t in st.session_state.tx_log if t['verdict'] == 'FRAUD')
safe    = total - flagged
flag_rate = (flagged / total * 100) if total > 0 else 0.0

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='label'><i class='fa-solid fa-receipt'></i>&nbsp; Total screened</div>
        <div class='value'>{total}</div>
    </div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='label'><i class='fa-solid fa-circle-check'></i>&nbsp; Cleared</div>
        <div class='value' style='color:#22c55e'>{safe}</div>
    </div>""", unsafe_allow_html=True)
with k3:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='label'><i class='fa-solid fa-triangle-exclamation'></i>&nbsp; Flagged</div>
        <div class='value' style='color:#ef4444'>{flagged}</div>
    </div>""", unsafe_allow_html=True)
with k4:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='label'><i class='fa-solid fa-percent'></i>&nbsp; Flag rate</div>
        <div class='value' style='color:#f59e0b'>{flag_rate:.1f}%</div>
    </div>""", unsafe_allow_html=True)



#  INPUT + RESULT COLUMNS

left, right = st.columns([1.1, 0.9], gap="large")

with left:
    st.markdown("<div class='section-header'>"
                "<i class='fa-solid fa-pen-to-square'></i>&nbsp; Transaction Details"
                "</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        tx_amount = st.number_input(
            "💳 Amount (USD)", min_value=0.01,
            max_value=25000.0, value=149.99, step=0.01)
        tx_time = st.number_input(
            "🕐 Time (seconds)", min_value=0,
            max_value=172800, value=43200, step=1)
    with c2:
        tx_type = st.selectbox(
            "📦 Transaction type",
            ["Online Purchase", "ATM Withdrawal",
             "POS Terminal", "Wire Transfer", "Contactless"])
        tx_country = st.selectbox(
            "🌍 Country",
            ["India", "USA", "UK", "Germany",
             "France", "UAE", "Unknown"])

    st.markdown("<div class='section-header'>"
                "<i class='fa-solid fa-wave-square'></i>&nbsp; PCA Feature Vector"
                "</div>", unsafe_allow_html=True)

    st.caption("V1–V14 (transaction behaviour features)")
    cols_a = st.columns(7)
    v_vals = []
    for i, col in enumerate(cols_a):
        v_vals.append(col.number_input(
            f"V{i+1}", value=round(np.random.uniform(-2, 2), 3),
            step=0.001, format="%.3f", key=f"va{i}"))

    cols_b = st.columns(7)
    for i, col in enumerate(cols_b):
        v_vals.append(col.number_input(
            f"V{i+8}", value=round(np.random.uniform(-2, 2), 3),
            step=0.001, format="%.3f", key=f"vb{i}"))

    st.caption("V15–V28 (network & timing features)")
    cols_c = st.columns(7)
    for i, col in enumerate(cols_c):
        v_vals.append(col.number_input(
            f"V{i+15}", value=round(np.random.uniform(-1, 1), 3),
            step=0.001, format="%.3f", key=f"vc{i}"))

    cols_d = st.columns(7)
    for i, col in enumerate(cols_d):
        v_vals.append(col.number_input(
            f"V{i+22}", value=round(np.random.uniform(-1, 1), 3),
            step=0.001, format="%.3f", key=f"vd{i}"))

    st.markdown("<br>", unsafe_allow_html=True)
    analyse_btn = st.button("⚡ Analyse Transaction", use_container_width=True)


#  PREDICTION
# 
with right:
    st.markdown("<div class='section-header'>"
                "<i class='fa-solid fa-chart-pie'></i>&nbsp; Risk Analysis"
                "</div>", unsafe_allow_html=True)

    if analyse_btn:
        # Build feature vector (29 features: V1-V28 + scaled Amount)
        scaled_amount = (tx_amount - 88.35) / 250.12   # approx mean/std
        scaled_time   = (tx_time   - 94813) / 47488

        feature_vector = np.array(v_vals[:28] + [scaled_amount, scaled_time]).reshape(1, -1)
        with st.spinner("Analysing transaction..."):
            time.sleep(0.6)
            prob    = float(model.predict(feature_vector, verbose=0)[0][0])
            verdict = "FRAUD" if prob >= THRESHOLD else "LEGITIMATE"

        risk_label, badge_class, risk_color = get_risk(prob)

        #  Verdict banner 
        if verdict == "FRAUD":
            st.markdown(f"""
            <div class='result-fraud'>
                <i class='fa-solid fa-skull-crossbones'
                   style='font-size:40px; color:#fca5a5'></i>
                <h2 style='color:#fca5a5; margin:10px 0 4px'>
                    FRAUD DETECTED</h2>
                <p style='color:#f87171; margin:0; font-size:14px'>
                    Transaction has been blocked</p>
                <span class='badge {badge_class}'
                      style='margin-top:12px; display:inline-block'>
                    {risk_label} RISK</span>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='result-safe'>
                <i class='fa-solid fa-shield-halved'
                   style='font-size:40px; color:#86efac'></i>
                <h2 style='color:#86efac; margin:10px 0 4px'>
                    TRANSACTION CLEARED</h2>
                <p style='color:#4ade80; margin:0; font-size:14px'>
                    No suspicious activity detected</p>
                <span class='badge {badge_class}'
                      style='margin-top:12px; display:inline-block'>
                    {risk_label} RISK</span>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        #  Gauge 
        st.markdown("<div class='gauge-wrap'>", unsafe_allow_html=True)
        st.markdown("<p style='text-align:center; color:#64748b; "
                    "font-size:12px; margin:0 0 4px; text-transform:uppercase;"
                    "letter-spacing:1px'>Fraud Probability Score</p>",
                    unsafe_allow_html=True)
        st.plotly_chart(make_gauge(prob),
                        use_container_width=True, config={'displayModeBar': False})
        st.markdown("</div>", unsafe_allow_html=True)

        #  Feature bar 
        st.markdown("<div class='section-header'>"
                    "<i class='fa-solid fa-bars-staggered'></i>"
                    "&nbsp; Feature Contribution</div>",
                    unsafe_allow_html=True)
        st.plotly_chart(make_feature_bar(np.array(v_vals[:28] + [scaled_amount])),
                        use_container_width=True, config={'displayModeBar': False})

        #  Details card 
        st.markdown(f"""
        <div class='metric-card' style='margin-top:8px'>
            <table style='width:100%; font-size:13px; color:#cbd5e1'>
                <tr>
                    <td style='padding:4px 0; color:#64748b'>
                        <i class='fa-solid fa-coins'></i>&nbsp; Amount</td>
                    <td style='text-align:right; font-weight:600'>
                        ${tx_amount:,.2f}</td>
                </tr>
                <tr>
                    <td style='padding:4px 0; color:#64748b'>
                        <i class='fa-solid fa-tag'></i>&nbsp; Type</td>
                    <td style='text-align:right'>{tx_type}</td>
                </tr>
                <tr>
                    <td style='padding:4px 0; color:#64748b'>
                        <i class='fa-solid fa-earth-asia'></i>&nbsp; Country</td>
                    <td style='text-align:right'>{tx_country}</td>
                </tr>
                <tr>
                    <td style='padding:4px 0; color:#64748b'>
                        <i class='fa-solid fa-brain'></i>&nbsp; Model score</td>
                    <td style='text-align:right; color:{risk_color};
                               font-weight:700'>{prob*100:.2f}%</td>
                </tr>
            </table>
        </div>""", unsafe_allow_html=True)

        #  Save to log 
        st.session_state.tx_log.append({
            'time'    : datetime.now().strftime("%H:%M:%S"),
            'amount'  : f"${tx_amount:,.2f}",
            'type'    : tx_type,
            'country' : tx_country,
            'score'   : f"{prob*100:.1f}%",
            'risk'    : risk_label,
            'verdict' : verdict,
            'badge'   : badge_class
        })
        st.rerun()

    else:
        st.markdown("""
        <div style='text-align:center; padding:60px 20px; color:#334155'>
            <i class='fa-solid fa-magnifying-glass-chart'
               style='font-size:56px; color:#1e3a5f'></i>
            <p style='margin:16px 0 4px; font-size:16px; color:#475569'>
                Awaiting transaction</p>
            <p style='font-size:13px; color:#334155'>
                Fill in the details and click Analyse</p>
        </div>""", unsafe_allow_html=True)



#  TRANSACTION LOG

st.markdown("<div class='section-header' style='margin-top:32px'>"
            "<i class='fa-solid fa-clock-rotate-left'></i>"
            "&nbsp; Transaction Log</div>", unsafe_allow_html=True)

if st.session_state.tx_log:
    rows = ""
    for tx in reversed(st.session_state.tx_log[-20:]):
        icon = ("fa-circle-xmark' style='color:#ef4444"
                if tx['verdict'] == 'FRAUD'
                else "fa-circle-check' style='color:#22c55e")
        rows += f"""
        <tr>
          <td><i class='fa-regular fa-clock'></i>&nbsp;{tx['time']}</td>
          <td>{tx['amount']}</td>
          <td>{tx['type']}</td>
          <td>{tx['country']}</td>
          <td>{tx['score']}</td>
          <td><span class='badge {tx['badge']}'>{tx['risk']}</span></td>
          <td><i class='fa-solid {icon}'></i>&nbsp;{tx['verdict']}</td>
        </tr>"""

    st.markdown(f"""
    <table class='log-table'>
        <thead>
          <tr>
            <th><i class='fa-solid fa-clock'></i> Time</th>
            <th><i class='fa-solid fa-coins'></i> Amount</th>
            <th><i class='fa-solid fa-tag'></i> Type</th>
            <th><i class='fa-solid fa-globe'></i> Country</th>
            <th><i class='fa-solid fa-percent'></i> Score</th>
            <th><i class='fa-solid fa-shield'></i> Risk</th>
            <th><i class='fa-solid fa-gavel'></i> Verdict</th>
          </tr>
        </thead>
        <tbody>{rows}</tbody>
    </table>""", unsafe_allow_html=True)

    if st.button("🗑️ Clear log"):
        st.session_state.tx_log = []
        st.rerun()
else:
    st.markdown("""
    <div style='text-align:center; padding:30px; color:#334155;
                border:1px dashed #1e2d40; border-radius:12px'>
        <i class='fa-solid fa-inbox'
           style='font-size:28px; color:#1e3a5f'></i>
        <p style='margin:10px 0 0; font-size:13px'>
            No transactions analysed yet</p>
    </div>""", unsafe_allow_html=True)