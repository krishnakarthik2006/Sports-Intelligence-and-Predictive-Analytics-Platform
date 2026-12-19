"""Cricket – Venue Analytics Page."""

import streamlit as st
import pandas as pd
from utils.data_loader import load_venue_stats, load_cricket_matches
from utils.chart_helpers import bar_chart, donut_chart, line_chart, grouped_bar, heatmap


def show():
    st.markdown("# 🏟️ Cricket — Venue Analytics")

    venues_df = load_venue_stats()
    matches   = load_cricket_matches()

    # ── Venue selector ────────────────────────────────────────────────────────
    all_venues = sorted(venues_df["venue"].unique())
    venue = st.selectbox("Select Venue", all_venues)

    vrow = venues_df[venues_df["venue"] == venue].iloc[0]

    # Helper: show N/A when value is 0 or sentinel (pipeline default when scores missing)
    def _fmt_score(v, sentinel=0):
        v = float(v)
        return "N/A" if (v == 0 or v >= 999) else str(round(v, 1))

    # ── KPI Cards ─────────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Venue Summary</p>',
                unsafe_allow_html=True)
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    c1.metric("Matches Played",  int(vrow["matches_played"]))
    c2.metric("Avg 1st Innings", _fmt_score(vrow["avg_first_innings"]))
    c3.metric("Avg 2nd Innings", _fmt_score(vrow["avg_second_innings"]))
    c4.metric("Highest Score",   _fmt_score(vrow["highest_score"]))
    c5.metric("Bat-First Win %", f"{vrow['bat_first_win_pct']:.1f}%")
    c6.metric("Chase Win %",     f"{vrow['chase_win_pct']:.1f}%")

    # ── Bat first vs chase ────────────────────────────────────────────────────
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<p class="section-header">Batting First vs Chasing</p>',
                    unsafe_allow_html=True)
        fig = donut_chart(
            ["Bat First Wins", "Chase Wins"],
            [int(vrow["bat_first_wins"]), int(vrow["chase_wins"])],
            title="Match Outcome by Batting Order"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        avg1 = float(vrow["avg_first_innings"])
        avg2 = float(vrow["avg_second_innings"])
        has_innings_data = avg1 > 0 and avg2 > 0

        st.markdown('<p class="section-header">Average Scores at this Venue</p>',
                    unsafe_allow_html=True)
        import plotly.graph_objects as go
        if has_innings_data:
            fig = go.Figure(go.Bar(
                x=["1st Innings Avg", "2nd Innings Avg"],
                y=[avg1, avg2],
                marker_color=["#00D4FF","#FF6B35"],
                text=[round(avg1,1), round(avg2,1)],
                textposition="outside",
            ))
            fig.update_layout(
                height=350, paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
                font=dict(color="#E0E0E0"), margin=dict(l=40,r=20,t=40,b=40),
                title=dict(text="Innings Score Comparison",
                           font=dict(color="#FFF",size=14)),
            )
            fig.update_xaxes(gridcolor="#2A2E3E")
            fig.update_yaxes(gridcolor="#2A2E3E")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Score data not available for this venue. "
                    "Run the ODI subprocess to enrich the dataset.")

    # ── Year-wise matches at venue ────────────────────────────────────────────
    st.markdown('<p class="section-header">Matches at this Venue per Year</p>',
                unsafe_allow_html=True)
    vm = matches[matches["venue"] == venue].copy()
    if not vm.empty:
        yr_vm = vm.groupby("year").size().reset_index(name="matches")
        fig = bar_chart(yr_vm, x="year", y="matches",
                        title=f"Matches at {venue.split(',')[0]} per Year", height=320)
        st.plotly_chart(fig, use_container_width=True)

    # ── Scores distribution at this venue ────────────────────────────────────
        st.markdown('<p class="section-header">Score Distribution at Venue</p>',
                    unsafe_allow_html=True)
        if "team1_score" in vm.columns and "team2_score" in vm.columns:
            all_scores = pd.concat([vm["team1_score"], vm["team2_score"]]).dropna()
        else:
            st.info("Score data not available for this venue in the current dataset.")
            all_scores = pd.Series(dtype=float)
        import plotly.express as px
        if len(all_scores) > 0:
            fig2 = px.histogram(
                all_scores, nbins=20, title="Score Frequency at this Venue",
                labels={"value":"Score","count":"Matches"},
                color_discrete_sequence=["#00D4FF"],
            )
            fig2.update_layout(
                height=320, paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
                font=dict(color="#E0E0E0"), margin=dict(l=40,r=20,t=40,b=40),
            )
            fig2.update_xaxes(gridcolor="#2A2E3E")
        fig2.update_yaxes(gridcolor="#2A2E3E")
        st.plotly_chart(fig2, use_container_width=True)

        # Top teams at venue
        st.markdown('<p class="section-header">Top Teams at this Venue</p>',
                    unsafe_allow_html=True)
        all_teams_v = pd.unique(vm[["team1","team2"]].values.ravel())
        team_records = []
        for t in all_teams_v:
            sub = vm[(vm["team1"] == t) | (vm["team2"] == t)]
            w = len(sub[sub["winner"] == t])
            team_records.append({
                "Team": t,
                "Matches": len(sub),
                "Wins": w,
                "Win %": round(w / len(sub) * 100, 1)
            })
        team_v_df = pd.DataFrame(team_records).sort_values("Win %", ascending=False)
        fig3 = bar_chart(team_v_df, x="Team", y="Win %",
                         title=f"Team Win % at {venue.split(',')[0]}", height=340)
        st.plotly_chart(fig3, use_container_width=True)
        st.dataframe(team_v_df.reset_index(drop=True), use_container_width=True)

    # ── All venues comparison ─────────────────────────────────────────────────
    st.markdown('<p class="section-header">All Venues — Bat-First Win % Comparison</p>',
                unsafe_allow_html=True)
    top_venues = venues_df.nlargest(15, "matches_played")
    fig = bar_chart(
        top_venues.sort_values("bat_first_win_pct", ascending=True),
        x="bat_first_win_pct", y="venue",
        title="Batting-First Win % (Top 15 Venues by Matches Played)",
        orientation="h", height=420,
    )
    st.plotly_chart(fig, use_container_width=True)
