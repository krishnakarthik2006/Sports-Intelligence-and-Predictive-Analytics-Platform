"""
Sports Performance Analytics & Visualization
DAV Project — Main Entry Point
Run with:  streamlit run app.py
"""

import streamlit as st

st.set_page_config(
    page_title="Sports Analytics Dashboard",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Base ── */
.stApp { background-color: #0E1117; }
.block-container { padding-top: 1.2rem; padding-bottom: 1rem; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A1628 0%, #0D1B2A 60%, #111827 100%);
    border-right: 1px solid #1E2D45;
}
section[data-testid="stSidebar"] > div { padding-top: 0 !important; }

/* Hide the default page navigation Streamlit injects */
section[data-testid="stSidebarNav"] { display: none !important; }
div[data-testid="stSidebarNavItems"] { display: none !important; }

/* ── Metric cards ── */
div[data-testid="metric-container"] {
    background: #1A1E2E;
    border: 1px solid #2A2E3E;
    border-radius: 10px;
    padding: 12px 16px;
}
div[data-testid="metric-container"] label {
    color: #888 !important;
    font-size: 11px !important;
    text-transform: uppercase;
    letter-spacing: 1px;
}
div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    color: #00D4FF !important;
    font-size: 22px !important;
    font-weight: 700 !important;
}

/* ── Section header ── */
.section-header {
    font-size: 1.15rem;
    font-weight: 700;
    color: #FFFFFF;
    border-bottom: 2px solid #00D4FF;
    padding-bottom: 5px;
    margin: 18px 0 12px 0;
}

/* ── Nav button base ── */
div[data-testid="stButton"] > button {
    width: 100%;
    text-align: left;
    background: transparent;
    border: none;
    color: #B0B8CC;
    padding: 8px 14px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    transition: background 0.15s, color 0.15s;
    line-height: 1.4;
}
div[data-testid="stButton"] > button:hover {
    background: rgba(0,212,255,0.08);
    color: #FFFFFF;
}

/* ── Info / warn boxes ── */
.info-box {
    background: #1A1E2E; border-left: 4px solid #00D4FF;
    border-radius: 6px; padding: 12px 16px; margin: 8px 0;
    color: #ccc; font-size: 14px;
}
.warn-box {
    background: #1E1A10; border-left: 4px solid #FFD700;
    border-radius: 6px; padding: 12px 16px; margin: 8px 0;
    color: #ccc; font-size: 14px;
}

/* ── Tabs ── */
button[data-baseweb="tab"] { font-size: 13px; font-weight: 600; }

/* ── Dataframe ── */
.stDataFrame { border-radius: 8px; }

/* ── Expander ── */
details > summary { color: #00D4FF; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ── Session state for active page ────────────────────────────────────────────
if "active_page" not in st.session_state:
    st.session_state.active_page = "🏠 Home"


def nav_to(page: str):
    st.session_state.active_page = page


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    # Logo / title
    st.markdown("""
    <div style="padding: 20px 16px 12px 16px; text-align: center;">
      <div style="font-size: 2.6rem; line-height: 1;">🏆</div>
      <div style="color: #00D4FF; font-size: 1.05rem; font-weight: 800;
                  margin: 6px 0 2px 0; letter-spacing: 0.5px;">
        Sports Analytics
      </div>
      <div style="color: #4A5568; font-size: 10px; letter-spacing: 1.5px;
                  text-transform: uppercase;">
        DAV Project Dashboard
      </div>
    </div>
    <div style="border-top: 1px solid #1E2D45; margin: 0 12px 10px 12px;"></div>
    """, unsafe_allow_html=True)

    # ── Navigation structure ──────────────────────────────────────────────────
    NAV = {
        "OVERVIEW": [
            ("🏠 Home",              "🏠 Home"),
        ],
        "🏏  CRICKET": [
            ("🏏 Teams",             "🏏 Teams"),
            ("🏏 Players",           "🏏 Players"),
            ("�️ Venues",            "🏟️ Venues"),
            ("� Tournaments",       "🏆 Tournaments"),
            ("⚖️ Compare",           "⚖️ Cricket Compare"),
        ],
        "⚽  FOOTBALL": [
            ("⚽ Football",          "⚽ Football"),
        ],
        "🎾  TENNIS": [
            ("🎾 Tennis",            "🎾 Tennis"),
        ],
        "🏸  BADMINTON": [
            ("🏸 Overview",          "🏸 Overview"),
            ("🏸 Players",           "🏸 Badminton Players"),
            ("⚖️ Compare",           "⚖️ Badminton Compare"),
        ],
        "ANALYTICS": [
            ("📊 EDA & Insights",    "📊 EDA & Insights"),
            ("🤖 ML Models",         "🤖 ML Models"),
            ("🔮 Prediction",        "🔮 Prediction"),
            ("🧪 Data Pipeline",     "🧪 Data Pipeline"),
            ("📚 Libraries & Viz",   "📚 Libraries & Viz"),
        ],
    }

    for section, items in NAV.items():
        st.markdown(f"""
        <div style="padding: 4px 14px 2px 14px; margin-top: 6px;">
          <span style="font-size: 9px; font-weight: 700; color: #3A4A6A;
                       letter-spacing: 2px; text-transform: uppercase;">
            {section}
          </span>
        </div>
        """, unsafe_allow_html=True)

        for label, page_key in items:
            is_active = st.session_state.active_page == page_key
            # Active item gets a highlighted style via inline span trick
            btn_label = f"▸  {label}" if is_active else f"   {label}"
            if st.button(
                btn_label,
                key=f"nav_{page_key}",
                use_container_width=True,
            ):
                nav_to(page_key)
                st.rerun()

        st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)

    # Active page indicator
    st.markdown(f"""
    <div style="border-top:1px solid #1E2D45; margin: 8px 12px 0 12px;
                padding-top: 10px; text-align: center;">
      <span style="font-size:10px; color: #3A4A6A;">CURRENT PAGE</span><br>
      <span style="font-size:12px; color: #00D4FF; font-weight:600;">
        {st.session_state.active_page}
      </span>
    </div>
    <div style="margin-top:14px; text-align:center;
                font-size:10px; color:#2A3A4A; padding-bottom:10px;">
      Python · Pandas · Scikit-learn<br>Plotly · Streamlit
    </div>
    """, unsafe_allow_html=True)


# ── Page Router ───────────────────────────────────────────────────────────────
page = st.session_state.active_page

if page == "🏠 Home":
    from src.home import show; show()

elif page == "🏏 Teams":
    from src.cricket_teams import show; show()

elif page == "🏏 Players":
    from src.cricket_players import show; show()

elif page == "�️ Venues":
    from src.cricket_venues import show; show()

elif page == "� Tournaments":
    from src.cricket_tournaments import show; show()

elif page == "⚖️ Cricket Compare":
    from src.cricket_compare import show; show()

elif page == "⚽ Football":
    from src.football import show; show()

elif page == "🎾 Tennis":
    from src.tennis import show; show()

elif page == "🏸 Overview":
    from src.badminton_overview import show; show()

elif page == "🏸 Badminton Players":
    from src.badminton_players import show; show()

elif page == "⚖️ Badminton Compare":
    from src.badminton_compare import show; show()

elif page == "📊 EDA & Insights":
    from src.eda import show; show()

elif page == "🤖 ML Models":
    from src.ml_models import show; show()

elif page == "🔮 Prediction":
    from src.prediction import show; show()

elif page == "🧪 Data Pipeline":
    from src.data_pipeline import show; show()

elif page == "📚 Libraries & Viz":
    from src.libraries import show; show()
