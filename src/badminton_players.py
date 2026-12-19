"""Badminton – Player Analytics Page."""

import streamlit as st
import pandas as pd
from utils.data_loader import (
    load_badminton, load_badminton_player_agg, load_badminton_year_stats,
)
from utils.chart_helpers import (
    bar_chart, line_chart, donut_chart, grouped_bar, stacked_bar,
)
import plotly.graph_objects as go


def show():
    st.markdown("# 🏸 Badminton — Player Analytics")

    bad       = load_badminton()
    player_df = load_badminton_player_agg()
    year_df   = load_badminton_year_stats()

    # ── Filters ───────────────────────────────────────────────────────────────
    col1, col2 = st.columns([1.5, 1])
    with col1:
        all_players = sorted(player_df["player"].unique())
        player = st.selectbox("Select Player", all_players)
    with col2:
        cat_disp = player_df[player_df["player"]==player]["category"].iloc[0] \
                   if not player_df[player_df["player"]==player].empty else "—"
        country  = player_df[player_df["player"]==player]["country"].iloc[0] \
                   if not player_df[player_df["player"]==player].empty else "—"
        st.markdown(f"""
        <div style="background:#1A1E2E;border-radius:8px;padding:14px 18px;
                    display:flex;gap:24px;margin-top:20px;">
          <div>
            <p style="color:#888;font-size:11px;margin:0;">CATEGORY</p>
            <p style="color:#00D4FF;font-size:1rem;font-weight:700;margin:2px 0 0 0;">
              {cat_disp}</p>
          </div>
          <div>
            <p style="color:#888;font-size:11px;margin:0;">COUNTRY</p>
            <p style="color:#FF6B35;font-size:1rem;font-weight:700;margin:2px 0 0 0;">
              {country}</p>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Career stats ───────────────────────────────────────────────────────────
    prow = player_df[player_df["player"] == player].iloc[0]

    st.markdown('<p class="section-header">Career Statistics</p>',
                unsafe_allow_html=True)
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    c1.metric("Tournaments",    int(prow["tournaments_entered"]))
    c2.metric("Years Active",   int(prow["years_active"]))
    c3.metric("Matches",        int(prow["total_matches"]))
    c4.metric("Win %",          f"{prow['career_win_pct']:.1f}%")
    c5.metric("Titles",         int(prow["titles"]))
    c6.metric("Medals",         int(prow["medals"]))

    c7,c8,c9,c10,c11,c12 = st.columns(6)
    c7.metric("🥇 Gold",    int(prow["golds"]))
    c8.metric("🥈 Silver",  int(prow["silvers"]))
    c9.metric("🥉 Bronze",  int(prow["bronzes"]))
    c10.metric("Finals",    int(prow["finals_reached"]))
    c11.metric("Semis",     int(prow["semis_reached"]))
    c12.metric("Career Span", f"{int(prow['first_year'])}–{int(prow['last_year'])}")

    # ── Medal distribution ────────────────────────────────────────────────────
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<p class="section-header">Medal Distribution</p>',
                    unsafe_allow_html=True)
        medal_vals = [int(prow["golds"]), int(prow["silvers"]), int(prow["bronzes"])]
        if sum(medal_vals) > 0:
            fig = donut_chart(["Gold","Silver","Bronze"], medal_vals,
                              title=f"{player} — Medal Breakdown")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No medals recorded for this player.")

    with col_b:
        st.markdown('<p class="section-header">Round Reached Distribution</p>',
                    unsafe_allow_html=True)
        pdata = bad[bad["player"] == player]
        rr_counts = pdata["round_reached"].value_counts().reset_index()
        rr_counts.columns = ["Round","Count"]
        rr_order = ["R64","R32","R16","QF","SF","F"]
        rr_counts["Round"] = pd.Categorical(rr_counts["Round"],
                                            categories=rr_order, ordered=True)
        rr_counts = rr_counts.sort_values("Round")
        fig = bar_chart(rr_counts, x="Round", y="Count",
                        title=f"{player} — Best Round Achieved", height=320)
        st.plotly_chart(fig, use_container_width=True)

    # ── Year-wise performance ─────────────────────────────────────────────────
    st.markdown('<p class="section-header">Year-wise Performance</p>',
                unsafe_allow_html=True)
    yr_p = year_df[year_df["player"] == player].copy()

    if not yr_p.empty:
        col_c, col_d = st.columns(2)
        with col_c:
            fig = grouped_bar(yr_p, x="year",
                              y_cols=["golds","silvers","bronzes"],
                              labels=["Gold","Silver","Bronze"],
                              title="Medals per Year", height=320)
            st.plotly_chart(fig, use_container_width=True)
        with col_d:
            fig = line_chart(yr_p, x="year", y="win_pct",
                             title="Win % Trend", height=320)
            st.plotly_chart(fig, use_container_width=True)

        fig = grouped_bar(yr_p, x="year",
                          y_cols=["titles","tournaments"],
                          labels=["Titles","Tournaments"],
                          title="Titles vs Tournaments Entered per Year", height=320)
        st.plotly_chart(fig, use_container_width=True)

    # ── Tournament performance ────────────────────────────────────────────────
    st.markdown('<p class="section-header">Performance by Tournament</p>',
                unsafe_allow_html=True)
    tourn_p = pdata.groupby("tournament").agg(
        entries=("year","count"),
        wins=("match_wins","sum"),
        matches=("total_matches","sum"),
        titles=("is_title","sum"),
        medals=("is_medal","sum"),
        best_round=("round_reached","last"),
    ).reset_index().sort_values("medals", ascending=False)

    tourn_p["win_pct"] = (tourn_p["wins"] / tourn_p["matches"].replace(0,1) * 100).round(1)
    fig = bar_chart(tourn_p.head(15), x="titles", y="tournament",
                    title=f"{player} — Titles per Tournament",
                    orientation="h", height=400)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("📋 Full Tournament Record"):
        st.dataframe(tourn_p.reset_index(drop=True), use_container_width=True)

    # ── Recent form (last 10 entries) ─────────────────────────────────────────
    st.markdown('<p class="section-header">Recent Form – Last 10 Entries</p>',
                unsafe_allow_html=True)
    recent = bad[bad["player"]==player].sort_values("year",ascending=False).head(10).copy()
    if not recent.empty:
        display_cols = ["year","tournament","category","round_reached",
                        "result","match_wins","match_losses","is_medal"]
        st.dataframe(
            recent[[c for c in display_cols if c in recent.columns]].reset_index(drop=True),
            use_container_width=True
        )
