"""Cricket – Player Analytics Page."""

import streamlit as st
import pandas as pd
import numpy as np
from utils.data_loader import load_player_stats, load_player_agg
from utils.chart_helpers import (
    bar_chart, line_chart, scatter_chart, donut_chart,
    grouped_bar, COLORS,
)
import plotly.graph_objects as go


def _safe_int(val, default=0):
    """Convert to int safely, returning default for NaN/None."""
    try:
        import math
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return default
        return int(val)
    except (ValueError, TypeError):
        return default


def show():
    st.markdown("# 🏏 Cricket — Player Analytics")

    player_stats = load_player_stats()
    player_agg   = load_player_agg()

    # ── Filters ───────────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns([1.2, 1.2, 0.6])
    with col1:
        all_players = sorted(player_agg["player"].unique())
        player = st.selectbox("Select Player", all_players)
    with col2:
        fmts_available = sorted(
            player_agg[player_agg["player"] == player]["format"].unique()
        )
        fmt = st.selectbox("Format", ["ALL"] + list(fmts_available))
    with col3:
        role_disp = player_agg[player_agg["player"] == player]["role"].iloc[0] \
                    if len(player_agg[player_agg["player"] == player]) > 0 else "—"
        st.markdown(f"""
        <div style='background:#1A1E2E;border-radius:8px;padding:12px;
                    text-align:center;margin-top:24px;'>
          <p style='color:#888;font-size:11px;margin:0;'>ROLE</p>
          <p style='color:#00D4FF;font-size:1.2rem;font-weight:700;margin:2px 0;'>
            {role_disp}
          </p>
        </div>
        """, unsafe_allow_html=True)

    # ── Filter agg stats ──────────────────────────────────────────────────────
    if fmt == "ALL":
        pa = player_agg[player_agg["player"] == player]
        pa_row = pa.sum(numeric_only=True)
        # Re-compute derived metrics from summed values
        total_innings  = _safe_int(pa["innings"].sum())
        total_runs     = _safe_int(pa["total_runs"].sum())
        total_balls    = _safe_int(pa["total_balls"].sum())
        total_wickets  = _safe_int(pa["total_wickets"].sum())
        bowl_runs_tot  = _safe_int(pa["total_bowl_runs"].sum())
        total_overs    = float(pa["total_overs"].sum())
        fifties        = _safe_int(pa["fifties"].sum())
        hundreds       = _safe_int(pa["hundreds"].sum())
        fours          = _safe_int(pa["total_fours"].sum())
        sixes          = _safe_int(pa["total_sixes"].sum())
        high_sc        = _safe_int(pa["highest_score"].max())
        ducks          = _safe_int(pa["ducks"].sum())
        matches_played = _safe_int(pa["matches"].sum())
    else:
        pa = player_agg[(player_agg["player"] == player) &
                        (player_agg["format"] == fmt)]
        if pa.empty:
            st.warning(f"No data for {player} in {fmt}.")
            return
        pa = pa.iloc[0]
        total_innings  = _safe_int(pa["innings"])
        total_runs     = _safe_int(pa["total_runs"])
        total_balls    = _safe_int(pa["total_balls"])
        total_wickets  = _safe_int(pa["total_wickets"])
        bowl_runs_tot  = _safe_int(pa["total_bowl_runs"])
        total_overs    = float(pa["total_overs"])
        fifties        = _safe_int(pa["fifties"])
        hundreds       = _safe_int(pa["hundreds"])
        fours          = _safe_int(pa["total_fours"])
        sixes          = _safe_int(pa["total_sixes"])
        high_sc        = _safe_int(pa["highest_score"])
        ducks          = _safe_int(pa["ducks"])
        matches_played = _safe_int(pa["matches"])

    bat_avg = round(total_runs / total_innings, 2) if total_innings > 0 else 0
    bat_sr  = round(total_runs / total_balls * 100, 2) if total_balls > 0 else 0
    bowl_avg = round(bowl_runs_tot / total_wickets, 2) if total_wickets > 0 else 0.0
    bowl_econ= round(bowl_runs_tot / total_overs, 2) if total_overs > 0 else 0.0

    role = player_agg[player_agg["player"] == player]["role"].iloc[0] \
           if len(player_agg[player_agg["player"] == player]) > 0 else "Batsman"

    # ── KPI Section ───────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Career Statistics</p>',
                unsafe_allow_html=True)

    if role in ["Batsman", "All-Rounder"]:
        st.markdown("**Batting**")
        bc1,bc2,bc3,bc4,bc5,bc6 = st.columns(6)
        bc1.metric("Matches",       matches_played)
        bc2.metric("Innings",       total_innings)
        bc3.metric("Runs",          f"{total_runs:,}")
        bc4.metric("Bat Average",   bat_avg)
        bc5.metric("Strike Rate",   bat_sr)
        bc6.metric("Highest Score", high_sc)

        bc7,bc8,bc9,bc10,_,_ = st.columns(6)
        bc7.metric("50s",   fifties)
        bc8.metric("100s",  hundreds)
        bc9.metric("Fours", fours)
        bc10.metric("Sixes",sixes)

    if role in ["Bowler", "All-Rounder"]:
        st.markdown("**Bowling**")
        wc1,wc2,wc3,wc4,wc5,_ = st.columns(6)
        wc1.metric("Wickets",     total_wickets)
        wc2.metric("Bowl Avg",    bowl_avg)
        wc3.metric("Economy",     bowl_econ)
        wc4.metric("Overs",       round(total_overs, 1))
        wc5.metric("4W / 5W hauls",
                   f"{int(player_agg[player_agg['player']==player]['four_wickets'].sum())} / "
                   f"{int(player_agg[player_agg['player']==player]['five_wickets'].sum())}")

    # ── Per-match stats (player_stats) ────────────────────────────────────────
    pdata = player_stats[player_stats["player"] == player].copy()
    if fmt != "ALL":
        pdata = pdata[pdata["format"] == fmt]

    if pdata.empty:
        st.info("No per-match data available.")
        return

    pdata = pdata.sort_values("date")

    # ── Runs over time ────────────────────────────────────────────────────────
    if role in ["Batsman", "All-Rounder"]:
        st.markdown('<p class="section-header">Batting Performance Over Time</p>',
                    unsafe_allow_html=True)

        col_a, col_b = st.columns(2)
        with col_a:
            year_bat = pdata.groupby("year").agg(
                runs=("bat_runs","sum"),
                innings=("bat_runs","count"),
                fifties=("is_fifty","sum"),
                hundreds=("is_hundred","sum"),
            ).reset_index()
            year_bat["avg"] = (year_bat["runs"] / year_bat["innings"]).round(2)
            fig = grouped_bar(year_bat, x="year",
                              y_cols=["runs"],
                              labels=["Runs"],
                              title="Runs Per Season", height=340)
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            fig = line_chart(year_bat, x="year", y="avg",
                             title="Batting Average Per Season", height=340)
            st.plotly_chart(fig, use_container_width=True)

        # Distribution of innings scores
        st.markdown('<p class="section-header">Innings Score Distribution</p>',
                    unsafe_allow_html=True)
        bins = [0,10,25,50,75,100,150,200,300]
        labels_b = ["0-9","10-24","25-49","50-74","75-99","100-149","150-199","200+"]
        pdata["score_bucket"] = pd.cut(pdata["bat_runs"], bins=bins, labels=labels_b, right=False)
        bucket_counts = pdata["score_bucket"].value_counts().sort_index().reset_index()
        bucket_counts.columns = ["Score Range","Innings"]
        fig = bar_chart(bucket_counts, x="Score Range", y="Innings",
                        title=f"{player} — Score Distribution", height=320)
        st.plotly_chart(fig, use_container_width=True)

        # Runs vs SR scatter
        st.markdown('<p class="section-header">Runs vs Strike Rate (per Innings)</p>',
                    unsafe_allow_html=True)
        scatter_data = pdata[pdata["bat_balls"] > 5][["bat_runs","bat_strike_rate","year","opponent"]].copy()
        fig = scatter_chart(scatter_data, x="bat_runs", y="bat_strike_rate",
                            color="year", hover_name="opponent",
                            title="Runs vs Strike Rate per Innings", height=380)
        st.plotly_chart(fig, use_container_width=True)

    # ── Bowling over time ──────────────────────────────────────────────────────
    if role in ["Bowler", "All-Rounder"]:
        st.markdown('<p class="section-header">Bowling Performance Over Time</p>',
                    unsafe_allow_html=True)

        year_bowl = pdata.groupby("year").agg(
            wickets=("bowl_wickets","sum"),
            runs_given=("bowl_runs","sum"),
            overs=("bowl_overs","sum"),
        ).reset_index()
        year_bowl["economy"] = np.where(
            year_bowl["overs"] > 0,
            (year_bowl["runs_given"] / year_bowl["overs"]).round(2),
            0.0
        )

        col_e, col_f = st.columns(2)
        with col_e:
            fig = bar_chart(year_bowl, x="year", y="wickets",
                            title="Wickets Per Season", height=320)
            st.plotly_chart(fig, use_container_width=True)
        with col_f:
            fig = line_chart(year_bowl, x="year", y="economy",
                             title="Economy Rate Trend", height=320)
            st.plotly_chart(fig, use_container_width=True)

    # ── Recent form (last 10 innings / bowling spells) ────────────────────────
    st.markdown('<p class="section-header">Recent Form – Last 10 Matches</p>',
                unsafe_allow_html=True)

    recent = pdata.sort_values("date", ascending=False).head(10).copy()
    recent["match_label"] = recent.apply(
        lambda r: f"vs {r['opponent']}\n{str(r['date'])[:10]}", axis=1
    )

    if role in ["Batsman", "All-Rounder"]:
        fig = bar_chart(recent.sort_values("date"), x="match_label", y="bat_runs",
                        title="Runs in Last 10 Innings", height=320)
        st.plotly_chart(fig, use_container_width=True)

    if role in ["Bowler", "All-Rounder"]:
        fig = bar_chart(recent.sort_values("date"), x="match_label", y="bowl_wickets",
                        title="Wickets in Last 10 Matches", height=300)
        st.plotly_chart(fig, use_container_width=True)

    # ── Raw data table ────────────────────────────────────────────────────────
    with st.expander("📋 View Match-by-Match Data"):
        show_cols = ["date","season","format","tournament","opponent","venue",
                     "bat_runs","bat_balls","bat_strike_rate","bat_dismissal",
                     "bowl_overs","bowl_wickets","bowl_runs","bowl_economy"]
        disp = recent[[c for c in show_cols if c in recent.columns]].copy()
        disp["date"] = disp["date"].astype(str).str[:10]
        st.dataframe(disp.reset_index(drop=True), use_container_width=True)
