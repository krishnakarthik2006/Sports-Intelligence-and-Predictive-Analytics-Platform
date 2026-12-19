"""Match Outcome Prediction Page — live ML inference."""

import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from utils.data_loader import load_cricket_matches, load_venue_stats, load_team_stats
from utils.ml_pipeline import (
    predict_match,
    load_artefacts,
    historical_team_win_pct,
    historical_venue_bat_first_win_pct,
)

MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"
)


def show():
    st.markdown("# 🔮 Match Outcome Prediction")

    if not os.path.exists(os.path.join(MODELS_DIR, "rf_model.pkl")):
        st.error("Models not found. Please visit the ML Models page first to train them.")
        return

    matches   = load_cricket_matches()
    venues_df = load_venue_stats()
    team_stats= load_team_stats()

    st.markdown("""
    <div class="info-box">
      Enter match details after the toss. The trained ML models estimate
      each team's estimated chance based on historical performance patterns.
      Predictions use post-toss inputs and are not calibrated confidence estimates.
    </div>
    """, unsafe_allow_html=True)

    # ── Input Form ────────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Match Details</p>',
                unsafe_allow_html=True)

    all_teams  = sorted(pd.unique(matches[["team1","team2"]].values.ravel()))
    all_venues = sorted(venues_df["venue"].unique())
    all_formats= sorted(matches["format"].unique())

    col1, col2 = st.columns(2)
    with col1:
        team1 = st.selectbox("Team 1 (Batting / Home)", all_teams, index=0)
    with col2:
        remaining = [t for t in all_teams if t != team1]
        team2 = st.selectbox("Team 2 (Opposition)", remaining,
                             index=min(1, len(remaining)-1))

    col3, col4, col5 = st.columns(3)
    with col3:
        fmt = st.selectbox("Format", all_formats)
    with col4:
        toss_winner = st.selectbox("Toss Winner", [team1, team2])
    with col5:
        toss_decision = st.selectbox("Toss Decision", ["bat","field"])

    col6, col7, col8 = st.columns(3)
    with col6:
        venue = st.selectbox("Venue", all_venues)
    with col7:
        season = st.slider("Season / Year", 2008, 2024, 2023)
    with col8:
        model_choice = st.selectbox("ML Model",
                                    ["Random Forest", "Logistic Regression"])
        model_key = "random_forest" if model_choice == "Random Forest" \
                    else "logistic_regression"

    # ── Historical win rate sliders ────────────────────────────────────────────
    st.markdown('<p class="section-header">Historical Performance Context</p>',
                unsafe_allow_html=True)

    history_cutoff = pd.Timestamp(year=int(season), month=1, day=1)
    default_t1 = historical_team_win_pct(
        matches, team1, history_cutoff, fmt
    ) * 100
    default_t2 = historical_team_win_pct(
        matches, team2, history_cutoff, fmt
    ) * 100
    default_vn = historical_venue_bat_first_win_pct(
        matches, venue, history_cutoff
    ) * 100

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        t1_pct = st.slider(
            f"{team1} Historical Win %",
            min_value=0.0, max_value=100.0,
            value=default_t1, step=0.5,
            help="Auto-filled from matches before the selected season. Adjust to simulate different form."
        )
    with col_b:
        t2_pct = st.slider(
            f"{team2} Historical Win %",
            min_value=0.0, max_value=100.0,
            value=default_t2, step=0.5,
        )
    with col_c:
        venue_pct = st.slider(
            "Venue Bat-First Win %",
            min_value=0.0, max_value=100.0,
            value=default_vn, step=0.5,
            help="Auto-filled from venue matches before the selected season."
        )

    # ── Predict ────────────────────────────────────────────────────────────────
    st.markdown("")
    predict_btn = st.button("🔮  Predict Match Outcome", type="primary",
                            use_container_width=True)

    if predict_btn:
        try:
            result = predict_match(
                team1=team1, team2=team2,
                format_str=fmt,
                toss_winner=toss_winner,
                toss_decision=toss_decision,
                season=season,
                team1_hist_win_pct=t1_pct / 100,
                team2_hist_win_pct=t2_pct / 100,
                venue_bat1_win_pct=venue_pct / 100,
                model_choice=model_key,
            )

            winner = result["predicted_winner"]
            t1_prob = result["team1_win_prob"]
            t2_prob = result["team2_win_prob"]

            # ── Result banner ─────────────────────────────────────────────────
            win_color = "#2ECC71"
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,#0D2A1A 0%,#1A2E1E 100%);
                        border-radius:14px;padding:30px 36px;margin:16px 0;
                        border:2px solid {win_color};text-align:center;">
              <p style="color:#888;font-size:13px;margin:0 0 8px 0;
                        text-transform:uppercase;letter-spacing:2px;">
                Predicted Winner</p>
              <h1 style="color:{win_color};margin:0;font-size:2.2rem;font-weight:800;">
                🏆 {winner}</h1>
              <p style="color:#ccc;margin:10px 0 0 0;font-size:1rem;">
                using {model_choice}</p>
            </div>
            """, unsafe_allow_html=True)

            # ── Probability gauge ─────────────────────────────────────────────
            st.markdown('<p class="section-header">Win Probability</p>',
                        unsafe_allow_html=True)

            col_x, col_y = st.columns(2)
            with col_x:
                st.markdown(f"""
                <div style="background:#1A1E2E;border-radius:10px;padding:20px;
                            text-align:center;border-left:4px solid #00D4FF;">
                  <p style="color:#888;font-size:11px;margin:0;">WIN PROBABILITY</p>
                  <p style="color:#00D4FF;font-size:2rem;font-weight:800;margin:6px 0;">
                    {t1_prob}%</p>
                  <p style="color:#ccc;font-size:1rem;font-weight:600;">{team1}</p>
                </div>
                """, unsafe_allow_html=True)
            with col_y:
                st.markdown(f"""
                <div style="background:#1A1E2E;border-radius:10px;padding:20px;
                            text-align:center;border-left:4px solid #FF6B35;">
                  <p style="color:#888;font-size:11px;margin:0;">WIN PROBABILITY</p>
                  <p style="color:#FF6B35;font-size:2rem;font-weight:800;margin:6px 0;">
                    {t2_prob}%</p>
                  <p style="color:#ccc;font-size:1rem;font-weight:600;">{team2}</p>
                </div>
                """, unsafe_allow_html=True)

            # ── Probability bar ────────────────────────────────────────────────
            st.markdown("")
            fig = go.Figure(go.Bar(
                x=[t1_prob, t2_prob],
                y=[team1, team2],
                orientation="h",
                marker_color=["#00D4FF","#FF6B35"],
                text=[f"{t1_prob}%", f"{t2_prob}%"],
                textposition="inside",
                textfont=dict(size=16, color="white"),
            ))
            fig.update_layout(
                height=180, xaxis=dict(range=[0,100]),
                paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
                font=dict(color="#E0E0E0", size=14),
                margin=dict(l=20, r=20, t=10, b=10),
            )
            fig.update_xaxes(gridcolor="#2A2E3E", showticklabels=False)
            fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

            # ── Input summary ─────────────────────────────────────────────────
            with st.expander("📋 Prediction Input Summary"):
                input_summary = pd.DataFrame({
                    "Feature": [
                        "Format","Toss Winner","Toss Decision",
                        "Season","Team 1 Historical Win %",
                        "Team 2 Historical Win %","Venue Bat-First Win %",
                        "Model Used",
                    ],
                    "Value": [
                        fmt, toss_winner, toss_decision,
                        season, f"{t1_pct}%",
                        f"{t2_pct}%", f"{venue_pct}%",
                        model_choice,
                    ]
                })
                st.dataframe(input_summary, use_container_width=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")

    else:
        # ── Placeholder UI ────────────────────────────────────────────────────
        st.markdown("""
        <div style="background:#1A1E2E;border-radius:12px;padding:40px;
                    text-align:center;border:1px dashed #2A2E3E;margin-top:16px;">
          <span style="font-size:3rem;">🏏</span>
          <p style="color:#666;font-size:1rem;margin:12px 0 0 0;">
            Fill in the match details above and click Predict to see the outcome.
          </p>
        </div>
        """, unsafe_allow_html=True)

    # ── How it works ──────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">How the Prediction Works</p>',
                unsafe_allow_html=True)
    st.markdown("""
    <div style="background:#1A1E2E;border-radius:10px;padding:20px;line-height:1.9;">
      <ol style="color:#ccc;font-size:13px;margin:0;padding-left:20px;">
        <li>Your inputs are encoded using the same <strong>LabelEncoders</strong> fitted
            during training.</li>
        <li>The feature vector is assembled in the exact order the model expects.</li>
        <li>For <strong>Logistic Regression</strong>, features are scaled using the
            saved <strong>StandardScaler</strong> before inference.</li>
        <li>For <strong>Random Forest</strong>, raw features are passed directly
            (no scaling needed).</li>
        <li><code>predict_proba()</code> returns the probability of team1 winning,
            which is displayed as the win percentage.</li>
        <li>The prediction is based purely on <em>pre-match features</em> — no
            live data or ball-by-ball information is used.</li>
      </ol>
    </div>
    """, unsafe_allow_html=True)
