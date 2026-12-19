"""Cricket - Team Analytics Page."""

import math
import streamlit as st
import pandas as pd
import numpy as np
from utils.data_loader import (
    load_cricket_matches, load_team_stats, load_team_year_stats,
)

def _safe_int(val, default=0):
    try:
        return default if (val is None or (isinstance(val, float) and math.isnan(val))) else int(val)
    except (ValueError, TypeError):
        return default
from utils.chart_helpers import (
    bar_chart, line_chart, donut_chart, grouped_bar,
    win_loss_bar, SPORT_PALETTE,
)


def _safe(series, col, default=0):
    """Safely get a value from a Series, returning default if missing."""
    try:
        return series[col]
    except KeyError:
        return default


def _team_matches(matches, team, fmt):
    """Filter matches for a team and format."""
    sub = matches[(matches["team1"] == team) | (matches["team2"] == team)]
    if fmt != "ALL":
        sub = sub[sub["format"] == fmt]
    return sub


def _score_for(row, team):
    """Extract the score for 'team' from a match row (real data has no score cols)."""
    # Real data: use win_by_runs / win_by_wickets to approximate
    if "team1_score" in row.index:
        return row["team1_score"] if row["team1"] == team else row["team2_score"]
    return np.nan


def show():
    st.markdown("# 🏏 Cricket — Team Analytics")

    matches       = load_cricket_matches()
    team_stats_df = load_team_stats()
    team_year_df  = load_team_year_stats()

    # ── Filters ───────────────────────────────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        all_formats = ["ALL", "T20", "ODI", "T20I"]
        fmt = st.selectbox("Format", all_formats)
    with col2:
        all_teams = sorted(pd.unique(matches[["team1", "team2"]].values.ravel()))
        team = st.selectbox("Select Team", all_teams)

    # ── Filter team stats ─────────────────────────────────────────────────────
    ts = team_stats_df[
        (team_stats_df["team"] == team) &
        (team_stats_df["format"] == fmt)
    ]
    if ts.empty:
        st.warning(f"No data available for **{team}** in **{fmt}** format.")
        return
    ts = ts.iloc[0]

    # ── Compute on-the-fly stats from match rows ──────────────────────────────
    tm = _team_matches(matches, team, fmt)
    total_matches  = len(tm)
    wins           = len(tm[tm["winner"] == team])
    losses         = len(tm[(tm["winner"] != team) & (tm["is_no_result"] == 0)
                              if "is_no_result" in tm.columns
                              else (tm["winner"] != team)])
    draws          = total_matches - wins - losses
    win_pct        = round(wins / total_matches * 100, 1) if total_matches > 0 else 0

    # Toss stats
    toss_taken     = tm[tm["toss_winner"] == team]
    toss_won_match = int(toss_taken["toss_match_win"].sum()) \
                     if "toss_match_win" in tm.columns else 0
    toss_lost_match= len(toss_taken) - toss_won_match

    # Margin stats (available in real data)
    runs_margins = tm[tm["result"] == "runs"]["win_by_runs"] \
                   if "result" in tm.columns and "win_by_runs" in tm.columns \
                   else pd.Series(dtype=float)
    wkt_margins  = tm[tm["result"] == "wickets"]["win_by_wickets"] \
                   if "result" in tm.columns and "win_by_wickets" in tm.columns \
                   else pd.Series(dtype=float)

    # Score stats (only available if pipeline included score cols)
    # Score columns exist AND have real data (not all-NaN from compat layer)
    has_scores = ("team1_score" in matches.columns and
                  matches["team1_score"].notna().any())

    # ── KPI Cards ─────────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Team Summary</p>', unsafe_allow_html=True)

    if has_scores:
        own_scores = pd.concat([
            tm[tm["team1"] == team]["team1_score"],
            tm[tm["team2"] == team]["team2_score"]
        ]).dropna()  # drop NaN before any numeric ops
        avg_score  = round(float(own_scores.mean()), 1) if len(own_scores) > 0 else "N/A"
        high_score = _safe_int(own_scores.max())         if len(own_scores) > 0 else "N/A"
        c1,c2,c3,c4,c5,c6 = st.columns(6)
        c1.metric("Matches",       total_matches)
        c2.metric("Wins",          wins)
        c3.metric("Losses",        losses)
        c4.metric("Win %",         f"{win_pct}%")
        c5.metric("Avg Score",     avg_score)
        c6.metric("Highest Score", high_score)
    else:
        c1,c2,c3,c4,c5,c6 = st.columns(6)
        c1.metric("Matches",       total_matches)
        c2.metric("Wins",          wins)
        c3.metric("Losses",        losses)
        c4.metric("Win %",         f"{win_pct}%")
        c5.metric("Toss Wins",     len(toss_taken))
        c6.metric("Bat First Wins",
                  int(_safe(ts, "bat_first_wins", 0)))

    # ── Win/Loss Donut + Toss donut ───────────────────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<p class="section-header">Win / Loss Distribution</p>',
                    unsafe_allow_html=True)
        labels = ["Wins", "Losses"]
        values = [wins, losses]
        if draws > 0:
            labels.append("No Result / Draw")
            values.append(draws)
        fig = donut_chart(labels, values, title=f"{team} — Result Split")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown('<p class="section-header">Toss vs Match Win</p>',
                    unsafe_allow_html=True)
        fig = donut_chart(
            ["Won After Toss Win", "Lost After Toss Win"],
            [toss_won_match, max(0, toss_lost_match)],
            title="Match Outcome After Winning Toss"
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Batting first vs chasing ──────────────────────────────────────────────
    if "batting_first_team" in matches.columns:
        col_c, col_d = st.columns(2)
        bf_matches = tm[tm["batting_first_team"] == team]
        ch_matches = tm[tm["batting_first_team"] != team]
        bf_wins = len(bf_matches[bf_matches["winner"] == team])
        ch_wins = len(ch_matches[ch_matches["winner"] == team])

        with col_c:
            st.markdown('<p class="section-header">Batting First Results</p>',
                        unsafe_allow_html=True)
            fig = donut_chart(
                ["Won", "Lost"],
                [bf_wins, max(0, len(bf_matches) - bf_wins)],
                title="When Batting First"
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_d:
            st.markdown('<p class="section-header">Chasing Results</p>',
                        unsafe_allow_html=True)
            fig = donut_chart(
                ["Won", "Lost"],
                [ch_wins, max(0, len(ch_matches) - ch_wins)],
                title="When Chasing"
            )
            st.plotly_chart(fig, use_container_width=True)

    # ── Year-wise performance ─────────────────────────────────────────────────
    st.markdown('<p class="section-header">Year-wise Performance</p>',
                unsafe_allow_html=True)

    ty = team_year_df[team_year_df["team"] == team].copy()
    if not ty.empty:
        fig = grouped_bar(
            ty, x="year",
            y_cols=["wins", "losses"],
            labels=["Wins", "Losses"],
            title=f"{team} — Wins & Losses per Year",
            height=370,
        )
        st.plotly_chart(fig, use_container_width=True)

        fig2 = line_chart(ty, x="year", y="win_pct",
                          title=f"{team} — Win % Trend Over Years", height=320)
        st.plotly_chart(fig2, use_container_width=True)

    # ── Last 10 matches ───────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Last 10 Matches</p>',
                unsafe_allow_html=True)

    recent_df = tm.sort_values("date", ascending=False).head(10).copy()

    if recent_df.empty:
        st.info("No recent matches found.")
    else:
        recent_df["result_lbl"] = recent_df["winner"].apply(
            lambda w: "W" if w == team else "L"
        )
        recent_df["opponent"] = recent_df.apply(
            lambda r: r["team2"] if r["team1"] == team else r["team1"], axis=1
        )
        recent_df["label"] = recent_df.apply(
            lambda r: f"vs {r['opponent'][:12]}\n{str(r['date'])[:10]}", axis=1
        )

        fig = win_loss_bar(
            recent_df["result_lbl"].tolist(),
            recent_df["label"].tolist(),
            title=f"{team} — Last 10 Match Results",
        )
        st.plotly_chart(fig, use_container_width=True)

        # If score columns exist, show run chart
        if has_scores:
            recent_df["score"] = recent_df.apply(
                lambda r: r["team1_score"] if r["team1"] == team
                          else r["team2_score"], axis=1
            )
            fig2 = bar_chart(
                recent_df.sort_values("date"), x="label", y="score",
                title=f"{team} — Runs Scored in Last 10 Matches", height=320,
            )
            st.plotly_chart(fig2, use_container_width=True)
        else:
            # Show win margin as proxy
            if "win_by_runs" in recent_df.columns:
                recent_df["margin_display"] = np.where(
                    recent_df["winner"] == team,
                    np.where(recent_df["result"] == "runs",
                             recent_df["win_by_runs"],
                             recent_df["win_by_wickets"]),
                    0
                )
                fig2 = bar_chart(
                    recent_df.sort_values("date"), x="label", y="margin_display",
                    title=f"{team} — Win Margin in Last 10 Matches", height=320,
                )
                st.plotly_chart(fig2, use_container_width=True)

        # Table — only show columns that actually exist
        display_cols = ["date", "opponent", "format", "venue",
                        "team1_score", "team2_score", "winner",
                        "win_by_runs", "win_by_wickets", "result"]
        disp_cols = [c for c in display_cols if c in recent_df.columns]
        disp = recent_df[disp_cols].copy()
        disp["date"] = disp["date"].astype(str).str[:10]
        st.dataframe(disp.reset_index(drop=True), use_container_width=True)

    # ── Head-to-head summary ──────────────────────────────────────────────────
    st.markdown('<p class="section-header">Head-to-Head vs All Opponents</p>',
                unsafe_allow_html=True)

    h2h_records = []
    for opp in [t for t in all_teams if t != team]:
        sub = matches[
            ((matches["team1"] == team) & (matches["team2"] == opp)) |
            ((matches["team1"] == opp)  & (matches["team2"] == team))
        ]
        if fmt != "ALL":
            sub = sub[sub["format"] == fmt]
        if len(sub) == 0:
            continue
        w = len(sub[sub["winner"] == team])
        h2h_records.append({
            "Opponent": opp,
            "Played":   len(sub),
            "Won":      w,
            "Lost":     len(sub) - w,
            "Win %":    round(w / len(sub) * 100, 1),
        })

    if h2h_records:
        h2h_df = pd.DataFrame(h2h_records).sort_values("Win %", ascending=False)
        fig = bar_chart(
            h2h_df, x="Opponent", y="Win %",
            title=f"{team} Win % vs Each Opponent", height=360
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(h2h_df.reset_index(drop=True), use_container_width=True)
