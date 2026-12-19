"""Home Page – Project overview and key statistics."""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from utils.data_loader import (
    load_cricket_matches, load_player_agg,
    load_badminton_player_agg, load_team_stats,
)
from utils.chart_helpers import donut_chart, bar_chart, line_chart, SPORT_PALETTE


def show():
    # ── Hero Banner ───────────────────────────────────────────────────────────
    st.markdown("""
    <div style="background:linear-gradient(135deg,#0D1B2A 0%,#1A2744 50%,#0D1B2A 100%);
                border-radius:16px;padding:36px 40px;margin-bottom:24px;
                border:1px solid #2A3A5E;">
      <div style="display:flex;align-items:center;gap:20px;">
        <span style="font-size:3.5rem;">🏆</span>
        <div>
          <h1 style="color:#FFFFFF;margin:0;font-size:2rem;font-weight:800;">
            Sports Performance Analytics
          </h1>
          <p style="color:#00D4FF;margin:4px 0 0 0;font-size:1rem;font-weight:500;">
            Data Analytics &amp; Visualization — DAV Project
          </p>
          <p style="color:#888;margin:6px 0 0 0;font-size:0.85rem;">
            Cricket · Badminton · Machine Learning · Interactive Dashboards
          </p>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    with st.spinner("Loading datasets…"):
        matches   = load_cricket_matches()
        team_stats= load_team_stats()
        pl_agg    = load_player_agg()
        bad_agg   = load_badminton_player_agg()

    # ── Top-level KPI cards ───────────────────────────────────────────────────
    st.markdown('<p class="section-header">📈 Dataset Overview</p>',
                unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Cricket Matches",   f"{len(matches):,}")
    c2.metric("Cricket Players",   f"{pl_agg['player'].nunique():,}")
    c3.metric("Teams",             f"{matches['team1'].nunique() + matches['team2'].nunique() - len(set(matches['team1']) & set(matches['team2']))} unique")
    c4.metric("Badminton Players", f"{bad_agg['player'].nunique():,}")
    c5.metric("Total Records",     "14,610+")

    st.markdown("")

    # ── Two column charts ─────────────────────────────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<p class="section-header">🏏 Cricket – Format Breakdown</p>',
                    unsafe_allow_html=True)
        fmt_counts = matches["format"].value_counts().reset_index()
        fmt_counts.columns = ["Format", "Matches"]
        fig = donut_chart(fmt_counts["Format"], fmt_counts["Matches"],
                          title="Matches by Format")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown('<p class="section-header">🏸 Badminton – Events Breakdown</p>',
                    unsafe_allow_html=True)
        bad_cat = bad_agg["category"].value_counts().reset_index()
        bad_cat.columns = ["Category", "Players"]
        fig = donut_chart(bad_cat["Category"], bad_cat["Players"],
                          title="Players by Category")
        st.plotly_chart(fig, use_container_width=True)

    # ── Matches per year ──────────────────────────────────────────────────────
    st.markdown('<p class="section-header">📅 Cricket Matches Per Year (All Formats)</p>',
                unsafe_allow_html=True)
    yr_data = matches.groupby(["year","format"]).size().reset_index(name="matches")
    fig = bar_chart(yr_data, x="year", y="matches", color="format",
                    title="Matches Played Per Year by Format", height=350)
    st.plotly_chart(fig, use_container_width=True)

    # ── Top run scorers ───────────────────────────────────────────────────────
    col_c, col_d = st.columns(2)

    with col_c:
        st.markdown('<p class="section-header">🏏 Top 10 Run Scorers (All Formats)</p>',
                    unsafe_allow_html=True)
        top_bat = (pl_agg.groupby("player")["total_runs"].sum()
                   .nlargest(10).reset_index())
        fig = bar_chart(top_bat, x="total_runs", y="player",
                        title="Runs Scored", orientation="h", height=380)
        st.plotly_chart(fig, use_container_width=True)

    with col_d:
        st.markdown('<p class="section-header">🏸 Top Badminton Players by Titles</p>',
                    unsafe_allow_html=True)
        top_titles = bad_agg.nlargest(10, "titles")[["player","titles","medals","country"]]
        fig = bar_chart(top_titles, x="titles", y="player",
                        title="Tournament Titles", orientation="h", height=380)
        st.plotly_chart(fig, use_container_width=True)

    # ── Win% heatmap by team ──────────────────────────────────────────────────
    st.markdown('<p class="section-header">🏏 IPL Team Win Percentage by Season</p>',
                unsafe_allow_html=True)

    ipl = matches[matches["format"] == "T20"].copy()
    all_teams = pd.unique(ipl[["team1","team2"]].values.ravel())
    years_list = sorted(ipl["year"].dropna().unique())

    heat_data = {}
    for team in all_teams:
        row = {}
        for yr in years_list:
            sub = ipl[(ipl["year"] == yr) &
                      ((ipl["team1"] == team) | (ipl["team2"] == team))]
            if len(sub) > 0:
                wp = len(sub[sub["winner"] == team]) / len(sub) * 100
                row[yr] = round(wp, 1)
            else:
                row[yr] = None
        heat_data[team] = row

    heat_df = pd.DataFrame(heat_data).T
    heat_df = heat_df.fillna(0)

    fig = go.Figure(go.Heatmap(
        z=heat_df.values,
        x=[str(int(y)) for y in heat_df.columns],
        y=heat_df.index.tolist(),
        colorscale="RdYlGn",
        zmin=0, zmax=100,
        colorbar=dict(title="Win %"),
        text=heat_df.values.round(1),
        texttemplate="%{text}",
        textfont=dict(size=10),
    ))
    fig.update_layout(
        height=420,
        paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
        font=dict(color="#E0E0E0", size=11),
        margin=dict(l=160, r=20, t=40, b=40),
        xaxis_title="Season", yaxis_title="",
        title=dict(text="Win % per Team per Season",
                   font=dict(color="#FFF", size=15)),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Project structure info ────────────────────────────────────────────────
    st.markdown('<p class="section-header">📋 Project Structure</p>',
                unsafe_allow_html=True)

    pipeline_cols = st.columns(5)
    steps = [
        ("📥", "Dataset",      "Cricket & Badminton\n14,610+ records"),
        ("🧹", "Preprocessing","Cleaning, types,\nmissing values,\noutliers"),
        ("⚙️", "Wrangling",    "Feature eng,\naggregation,\nmerging"),
        ("📊", "EDA",          "Team, player,\nvenue, tournament\ninsights"),
        ("🤖", "ML Models",    "Logistic Reg\nvs Random Forest\ncomparison"),
    ]
    arrows = ["→", "→", "→", "→"]
    for i, (icon, title, desc) in enumerate(steps):
        with pipeline_cols[i]:
            st.markdown(f"""
            <div style="background:#1A1E2E;border-radius:10px;padding:16px;
                        text-align:center;border:1px solid #2A2E3E;height:130px;">
              <div style="font-size:1.8rem;">{icon}</div>
              <div style="color:#00D4FF;font-weight:700;font-size:0.95rem;
                          margin:6px 0 4px 0;">{title}</div>
              <div style="color:#888;font-size:0.75rem;
                          white-space:pre-line;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("")
    st.markdown("""
    <div class="info-box">
      <strong>Navigation:</strong> Use the sidebar to explore Cricket analytics,
      Badminton analytics, interactive EDA charts, ML model comparison, and the
      live prediction interface.
    </div>
    """, unsafe_allow_html=True)
