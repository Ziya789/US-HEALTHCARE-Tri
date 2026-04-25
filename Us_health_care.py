import streamlit as st
import pickle
import numpy as np
import time
from datetime import datetime

# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="US Healthcare Triage System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── LOAD MODELS ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    with open("best_model_pipeline.pkl", "rb") as f:
        pipeline = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    return pipeline, label_encoder

pipeline, label_encoder = load_models()

# ─── TEAM CONFIG ──────────────────────────────────────────────────────────────
TEAM_CONFIG = {
    "Provider Team": {
        "icon": "🏥",
        "color": "#2563EB",
        "bg": "#EFF6FF",
        "border": "#BFDBFE",
        "description": "Handles missing clinical documentation, provider info, and patient demographic gaps.",
        "contact": "provider-team@healthcare.org",
        "sla": "24–48 hours"
    },
    "Pre-Cert Team": {
        "icon": "📋",
        "color": "#7C3AED",
        "bg": "#F5F3FF",
        "border": "#DDD6FE",
        "description": "Manages prior authorizations, pre-certifications, and approval-related issues.",
        "contact": "precert-team@healthcare.org",
        "sla": "2–4 hours"
    },
    "Appeals Team": {
        "icon": "⚖️",
        "color": "#D97706",
        "bg": "#FFFBEB",
        "border": "#FDE68A",
        "description": "Reviews denied claims, processes reconsiderations and peer-to-peer reviews.",
        "contact": "appeals-team@healthcare.org",
        "sla": "24–72 hours"
    },
    "Grievance Team": {
        "icon": "📢",
        "color": "#DC2626",
        "bg": "#FEF2F2",
        "border": "#FECACA",
        "description": "Addresses member complaints, escalations, and quality-of-care concerns.",
        "contact": "grievance-team@healthcare.org",
        "sla": "24 hours"
    },
    "Eligibility Team": {
        "icon": "🔍",
        "color": "#059669",
        "bg": "#ECFDF5",
        "border": "#A7F3D0",
        "description": "Resolves coverage issues, insurance verification, and benefit plan mismatches.",
        "contact": "eligibility-team@healthcare.org",
        "sla": "4–8 hours"
    },
    "Duplicate Team": {
        "icon": "🔄",
        "color": "#64748B",
        "bg": "#F8FAFC",
        "border": "#CBD5E1",
        "description": "Identifies and resolves duplicate claim submissions and redundant records.",
        "contact": "duplicate-team@healthcare.org",
        "sla": "1–2 hours"
    },
}

# ─── EXAMPLE SCENARIOS ────────────────────────────────────────────────────────
EXAMPLES = {
    "🏥 Provider": [
        "Patient date of birth is missing from the claim",
        "Medical records not attached to submission",
        "NPI number not provided by billing office",
        "Diagnosis code ICD-10 is missing",
        "Discharge summary not included",
    ],
    "📋 Pre-Cert": [
        "Surgery was done without any prior authorization",
        "Authorization number has expired",
        "MRI performed without prior auth approval",
        "Home health services not pre-authorized",
        "Auth units have been exhausted",
    ],
    "⚖️ Appeals": [
        "Claim was denied but provider says it's wrong",
        "New supporting documents submitted after denial",
        "Medical necessity denial is being challenged",
        "Provider requesting peer to peer review",
        "Expedited appeal filed by member",
    ],
    "📢 Grievance": [
        "Member is angry about payment delay",
        "Patient complaint about poor service experience",
        "Member filed formal complaint with state department",
        "Billing harassment reported by member",
        "Quality of care complaint submitted",
    ],
    "🔍 Eligibility": [
        "Insurance was inactive on the date of service",
        "Wrong insurance plan was selected on the claim",
        "Member ID not found in payer system",
        "Coverage had lapsed at time of service",
        "COBRA coverage not active",
    ],
    "🔄 Duplicate": [
        "Same claim has been submitted twice",
        "Claim already processed and paid previously",
        "Identical claim found in the database",
        "Provider submitted same encounter twice",
        "Original claim already finalized",
    ],
}

# ─── CUSTOM CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

    /* Global */
    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }

    /* Hide Streamlit branding */
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

    /* Header */
    .app-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 50%, #0F172A 100%);
        border-radius: 16px;
        padding: 32px 40px;
        margin-bottom: 28px;
        border: 1px solid #1E40AF33;
        position: relative;
        overflow: hidden;
    }
    .app-header::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -10%;
        width: 300px;
        height: 300px;
        background: radial-gradient(circle, #3B82F620 0%, transparent 70%);
        border-radius: 50%;
    }
    .header-title {
        font-size: 2rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .header-subtitle {
        font-size: 0.95rem;
        color: #94A3B8;
        margin-top: 6px;
        font-weight: 400;
    }
    .header-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #1D4ED8;
        color: #BFDBFE;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 500;
        margin-top: 12px;
    }

    /* Input section */
    .input-section {
        background: #FFFFFF;
        border: 1.5px solid #E2E8F0;
        border-radius: 14px;
        padding: 28px;
        margin-bottom: 24px;
        box-shadow: 0 1px 6px rgba(0,0,0,0.04);
    }
    .section-label {
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 10px;
    }

    /* Textarea styling */
    .stTextArea textarea {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.92rem !important;
        border: 1.5px solid #CBD5E1 !important;
        border-radius: 10px !important;
        background: #F8FAFC !important;
        padding: 14px !important;
        color: #0F172A !important;
        transition: border-color 0.2s;
    }
    .stTextArea textarea:focus {
        border-color: #3B82F6 !important;
        box-shadow: 0 0 0 3px #3B82F620 !important;
    }

    /* Button */
    .stButton > button {
        background: linear-gradient(135deg, #1D4ED8, #2563EB) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 14px 36px !important;
        font-size: 0.95rem !important;
        font-weight: 600 !important;
        font-family: 'IBM Plex Sans', sans-serif !important;
        letter-spacing: 0.2px;
        transition: all 0.2s !important;
        width: 100% !important;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #1E40AF, #1D4ED8) !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.4) !important;
    }

    /* Result card */
    .result-card {
        border-radius: 16px;
        padding: 28px 32px;
        margin: 20px 0;
        border-left: 5px solid;
        box-shadow: 0 4px 20px rgba(0,0,0,0.07);
        animation: slideIn 0.4s ease;
    }
    @keyframes slideIn {
        from { opacity: 0; transform: translateY(12px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    .result-team-name {
        font-size: 1.6rem;
        font-weight: 700;
        letter-spacing: -0.3px;
    }
    .result-description {
        font-size: 0.92rem;
        margin-top: 8px;
        line-height: 1.6;
    }

    /* Confidence bar */
    .conf-bar-outer {
        background: #E2E8F0;
        border-radius: 8px;
        height: 10px;
        margin-top: 4px;
        overflow: hidden;
    }
    .conf-bar-inner {
        height: 100%;
        border-radius: 8px;
        transition: width 0.8s ease;
    }

    /* Info pill */
    .info-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background: #F1F5F9;
        border: 1px solid #E2E8F0;
        border-radius: 20px;
        padding: 5px 13px;
        font-size: 0.8rem;
        color: #475569;
        margin: 4px 4px 4px 0;
        font-weight: 500;
    }

    /* History table */
    .history-row {
        background: #FFFFFF;
        border: 1px solid #F1F5F9;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        gap: 12px;
        transition: box-shadow 0.2s;
    }
    .history-row:hover {
        box-shadow: 0 2px 12px rgba(0,0,0,0.07);
    }

    /* Sidebar */
    .sidebar-team-card {
        background: white;
        border: 1px solid #F1F5F9;
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 8px;
        cursor: pointer;
        transition: all 0.2s;
    }
    .sidebar-team-card:hover {
        border-color: #CBD5E1;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }

    /* Stats card */
    .stat-card {
        background: white;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .stat-number {
        font-size: 2rem;
        font-weight: 700;
        color: #0F172A;
    }
    .stat-label {
        font-size: 0.8rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-top: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ─── SESSION STATE ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "total_routed" not in st.session_state:
    st.session_state.total_routed = 0
if "selected_example" not in st.session_state:
    st.session_state.selected_example = ""

# ─── HEADER ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:16px;">
        <div>
            <h1 class="header-title">🏥 US Healthcare Triage System</h1>
            <p class="header-subtitle">AI-powered case routing for healthcare operations — describe your case, we route it instantly.</p>
            <span class="header-badge">⚡ Powered by Machine Learning</span>
        </div>
        <div style="text-align:right;">
            <div style="color:#94A3B8; font-size:0.8rem;">6 Routing Teams</div>
            <div style="color:#F8FAFC; font-size:1.1rem; font-weight:600; margin-top:2px;">Instant Decisions</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📊 Session Stats")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{st.session_state.total_routed}</div>
            <div class="stat-label">Routed</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{len(TEAM_CONFIG)}</div>
            <div class="stat-label">Teams</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🗂 Teams Overview")
    for team, cfg in TEAM_CONFIG.items():
        st.markdown(f"""
        <div class="sidebar-team-card">
            <div style="display:flex; align-items:center; gap:8px;">
                <span style="font-size:1.2rem;">{cfg['icon']}</span>
                <div>
                    <div style="font-weight:600; font-size:0.85rem; color:#0F172A;">{team}</div>
                    <div style="font-size:0.72rem; color:#94A3B8;">SLA: {cfg['sla']}</div>
                </div>
            </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📁 Quick Examples")
    for category, examples in EXAMPLES.items():
        with st.expander(category, expanded=False):
            for ex in examples:
                if st.button(f"↗ {ex[:40]}...", key=ex, use_container_width=True):
                    st.session_state.selected_example = ex

# ─── MAIN CONTENT ─────────────────────────────────────────────────────────────
col_main, col_info = st.columns([3, 2], gap="large")

with col_main:
    st.markdown("""
    <div class="input-section">
        <div class="section-label">📝 Describe the Case Scenario</div>
    </div>""", unsafe_allow_html=True)

    default_text = st.session_state.selected_example if st.session_state.selected_example else ""

    scenario_input = st.text_area(
        label="Case Scenario",
        value=default_text,
        placeholder="e.g., 'Patient DOB is missing from claim'\n      'No prior authorization obtained for surgery'\n      'Member is angry about payment delay'\n      'Same claim submitted twice'",
        height=160,
        label_visibility="collapsed"
    )

    if st.session_state.selected_example:
        st.session_state.selected_example = ""

    run_col, clear_col = st.columns([3, 1])
    with run_col:
        analyze_btn = st.button("🔍 Analyze & Route Case", use_container_width=True)
    with clear_col:
        if st.button("🗑 Clear", use_container_width=True):
            st.rerun()

# ─── PREDICTION ───────────────────────────────────────────────────────────────
if analyze_btn:
    if not scenario_input.strip():
        st.warning("⚠️ Please describe the case scenario before analyzing.")
    else:
        with st.spinner("Analyzing case..."):
            time.sleep(0.5)

        proba = pipeline.predict_proba([scenario_input.strip()])[0]
        pred_idx = np.argmax(proba)
        pred_team = label_encoder.classes_[pred_idx]
        confidence = proba[pred_idx]
        cfg = TEAM_CONFIG[pred_team]

        st.session_state.total_routed += 1
        st.session_state.history.insert(0, {
            "scenario": scenario_input.strip(),
            "team": pred_team,
            "confidence": confidence,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        })
        if len(st.session_state.history) > 20:
            st.session_state.history = st.session_state.history[:20]

        with col_main:
            # Main result card
            conf_pct = int(confidence * 100)
            conf_color = "#16A34A" if conf_pct >= 80 else "#D97706" if conf_pct >= 60 else "#DC2626"

            st.markdown(f"""
            <div class="result-card" style="background:{cfg['bg']}; border-left-color:{cfg['color']};">
                <div style="display:flex; align-items:center; gap:12px; margin-bottom:14px;">
                    <span style="font-size:2.4rem;">{cfg['icon']}</span>
                    <div>
                        <div style="font-size:0.75rem; font-weight:600; color:{cfg['color']}; text-transform:uppercase; letter-spacing:1px;">
                            ROUTED TO
                        </div>
                        <div class="result-team-name" style="color:{cfg['color']};">{pred_team}</div>
                    </div>
                </div>
                <p class="result-description" style="color:#374151;">{cfg['description']}</p>

                <div style="margin-top:16px;">
                    <div style="display:flex; justify-content:space-between; font-size:0.8rem; color:#6B7280; margin-bottom:4px;">
                        <span>Model Confidence</span>
                        <span style="color:{conf_color}; font-weight:700;">{conf_pct}%</span>
                    </div>
                    <div class="conf-bar-outer">
                        <div class="conf-bar-inner" style="width:{conf_pct}%; background:{conf_color};"></div>
                    </div>
                </div>

                <div style="margin-top:16px; display:flex; flex-wrap:wrap; gap:6px;">
                    <span class="info-pill">📧 {cfg['contact']}</span>
                    <span class="info-pill">⏱ SLA: {cfg['sla']}</span>
                    <span class="info-pill">🕐 {datetime.now().strftime('%H:%M:%S')}</span>
                </div>
            </div>""", unsafe_allow_html=True)

            # Confidence breakdown
            with st.expander("📊 Full Confidence Breakdown", expanded=False):
                sorted_teams = sorted(
                    zip(label_encoder.classes_, proba),
                    key=lambda x: x[1],
                    reverse=True
                )
                for team, prob in sorted_teams:
                    pct = int(prob * 100)
                    tc = TEAM_CONFIG[team]
                    st.markdown(f"""
                    <div style="margin-bottom:10px;">
                        <div style="display:flex; justify-content:space-between; font-size:0.85rem; margin-bottom:3px;">
                            <span>{tc['icon']} {team}</span>
                            <span style="font-weight:600; color:{tc['color']};">{pct}%</span>
                        </div>
                        <div class="conf-bar-outer">
                            <div class="conf-bar-inner" style="width:{pct}%; background:{tc['color']};"></div>
                        </div>
                    </div>""", unsafe_allow_html=True)

# ─── RIGHT COLUMN INFO ─────────────────────────────────────────────────────────
with col_info:
    st.markdown("### 🗺 Routing Reference Guide")

    for team, cfg in TEAM_CONFIG.items():
        with st.expander(f"{cfg['icon']} {team}", expanded=False):
            st.markdown(f"""
            <div style="padding:4px 0;">
                <p style="font-size:0.85rem; color:#374151; line-height:1.6; margin:0 0 10px 0;">{cfg['description']}</p>
                <div class="info-pill">⏱ {cfg['sla']}</div>
                <div class="info-pill">📧 {cfg['contact']}</div>
            </div>""", unsafe_allow_html=True)

            # Show example triggers
            for cat, exs in EXAMPLES.items():
                if cfg['icon'] in cat:
                    st.markdown("**Example triggers:**")
                    for ex in exs[:3]:
                        st.markdown(f"<div style='font-size:0.8rem; color:#6B7280; padding:2px 0;'>• {ex}</div>", unsafe_allow_html=True)

# ─── HISTORY ──────────────────────────────────────────────────────────────────
if st.session_state.history:
    st.markdown("---")
    st.markdown("### 📋 Routing History (This Session)")

    clear_hist = st.button("🗑 Clear History", key="clear_hist")
    if clear_hist:
        st.session_state.history = []
        st.rerun()

    for i, record in enumerate(st.session_state.history[:10]):
        tcfg = TEAM_CONFIG[record['team']]
        conf_pct = int(record['confidence'] * 100)
        st.markdown(f"""
        <div class="history-row">
            <span style="font-size:1.4rem;">{tcfg['icon']}</span>
            <div style="flex:1; min-width:0;">
                <div style="font-size:0.85rem; color:#0F172A; font-weight:500; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">
                    {record['scenario'][:80]}{'...' if len(record['scenario']) > 80 else ''}
                </div>
                <div style="font-size:0.75rem; color:#94A3B8; margin-top:2px;">
                    {record['timestamp']}
                </div>
            </div>
            <div style="text-align:right; flex-shrink:0;">
                <div style="font-size:0.8rem; font-weight:700; color:{tcfg['color']};">{record['team']}</div>
                <div style="font-size:0.72rem; color:#94A3B8;">{conf_pct}% conf.</div>
            </div>
        </div>""", unsafe_allow_html=True)

# ─── FOOTER ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; padding:16px 0; color:#94A3B8; font-size:0.82rem;">
    🏥 US Healthcare Triage System &nbsp;|&nbsp; AI-Powered Case Routing &nbsp;|&nbsp; 6 Specialized Teams &nbsp;|&nbsp; Built with Streamlit
</div>
""", unsafe_allow_html=True)
