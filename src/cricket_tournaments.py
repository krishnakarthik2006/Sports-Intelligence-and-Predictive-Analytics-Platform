"""Cricket – Tournament Analytics Page."""

import streamlit as st
import pandas as pd
from utils.data_loader import load_cricket_matches, load_tournament_stats
from utils.chart_helpers import bar_chart, line_chart, grouped_bar, donut_chart


def show():
    st.markdown("# 🏆 Cricket — Tournament Analytics")

    matches = load_cricket_matches()
    tourn_df = load_tournament_stats()

    # ── Overview cards ────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Tournament Overview</p>',
                unsafe_allow_html=True)

    all_tournaments = sorted(matches["tournament"].unique())
    c1,c2,c3 = st.columns(3)
    c1.metric("Total Tournaments", len(all_tournaments))
    c2.metric("Total Matches",     len(matches))
    c3.metric("Seasons / Years",   matches["year"].nunique())

    # ── Matches per tournament ────────────────────────────────────────────────
    tourn_counts = matches["tournament"].value_counts().reset_index()
    tourn_counts.columns = ["Tournament","Matches"]
    fig = bar_chart(tourn_counts.nlargest(15,"Matches"), x="Matches", y="Tournament",
                    title="Matches per Tournament (Top 15)", orientation="h", height=400)
    st.plotly_chart(fig, use_container_width=True)

    # ── Team performance in selected tournament ───────────────────────────────
    st.markdown('<p class="section-header">Team Performance in a Tournament</p>',
                unsafe_allow_html=True)

    col1, col2 = st.columns([1.5, 1])
    with col1:
        sel_tourn = st.selectbox("Select Tournament", all_tournaments)
    with col2:
        all_teams = sorted(pd.unique(matches[["team1","team2"]].values.ravel()))
        sel_team  = st.selectbox("Select Team", all_teams)

    t_data = tourn_df[(tourn_df["tournament"] == sel_tourn) &
                      (tourn_df["team"] == sel_team)]

    if t_data.empty:
        st.info(f"{sel_team} has no recorded matches in {sel_tourn}.")
    else:
        row = t_data.iloc[0]
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Matches", int(row["matches"]))
        c2.metric("Wins",    int(row["wins"]))
        c3.metric("Losses",  int(row["losses"]))
        c4.metric("Win %",   f"{row['win_pct']:.1f}%")

    # ── Year-wise matches in tournament ───────────────────────────────────────
    tourn_m = matches[matches["tournament"] == sel_tourn].copy()
    if not tourn_m.empty:
        yr_tourn = tourn_m.groupby("year").size().reset_index(name="matches")
        fig = line_chart(yr_tourn, x="year", y="matches",
                         title=f"{sel_tourn} — Matches per Year", height=300)
        st.plotly_chart(fig, use_container_width=True)

    # ── All teams in tournament ───────────────────────────────────────────────
    st.markdown('<p class="section-header">All Team Performance in this Tournament</p>',
                unsafe_allow_html=True)
    all_in_tourn = tourn_df[tourn_df["tournament"] == sel_tourn].copy()
    if not all_in_tourn.empty:
        all_in_tourn = all_in_tourn.sort_values("win_pct", ascending=False)
        fig = grouped_bar(all_in_tourn, x="team",
                          y_cols=["wins","losses"],
                          labels=["Wins","Losses"],
                          title=f"Team W/L in {sel_tourn}", height=380)
        st.plotly_chart(fig, use_container_width=True)

        fig2 = bar_chart(all_in_tourn, x="team", y="win_pct",
                         title=f"Win % in {sel_tourn}", height=340)
        st.plotly_chart(fig2, use_container_width=True)

    # ── IPL Champions (season winners) ───────────────────────────────────────
    ipl_m = matches[matches["format"] == "T20"].copy()
    if not ipl_m.empty:
        st.markdown('<p class="section-header">IPL Season Final Winners</p>',
                    unsafe_allow_html=True)
        # Last match of each season = the final
        season_finals = (
            ipl_m.sort_values("date")
            .groupby("season").last().reset_index()
        )[["season","winner"]]
        season_finals.columns = ["Season","Champion"]

        champion_counts = season_finals["Champion"].value_counts().reset_index()
        champion_counts.columns = ["Team","Titles"]

        col_e, col_f = st.columns(2)
        with col_e:
            fig = bar_chart(champion_counts, x="Titles", y="Team",
                            title="IPL Titles Won", orientation="h", height=350)
            st.plotly_chart(fig, use_container_width=True)
        with col_f:
            fig = donut_chart(champion_counts["Team"], champion_counts["Titles"],
                              title="IPL Title Distribution")
            st.plotly_chart(fig, use_container_width=True)

        st.dataframe(season_finals.reset_index(drop=True), use_container_width=True)

    # ── International tournament summary ──────────────────────────────────────
    intl_m = matches[matches["format"].isin(["ODI","T20I"])].copy()
    if not intl_m.empty:
        st.markdown('<p class="section-header">International Tournaments — Team Summary</p>',
                    unsafe_allow_html=True)
        intl_tourn = intl_m[intl_m["tournament"].isin([
            "ICC ODI World Cup","ICC T20 World Cup","ICC Champions Trophy","Asia Cup"
        ])].copy()
        if not intl_tourn.empty:
            summary = []
            for team in pd.unique(intl_tourn[["team1","team2"]].values.ravel()):
                for t in intl_tourn["tournament"].unique():
                    sub = intl_tourn[
                        ((intl_tourn["team1"] == team) | (intl_tourn["team2"] == team)) &
                        (intl_tourn["tournament"] == t)
                    ]
                    if len(sub) == 0:
                        continue
                    w = len(sub[sub["winner"] == team])
                    summary.append({
                        "Team": team, "Tournament": t,
                        "Played": len(sub), "Won": w,
                        "Win %": round(w/len(sub)*100,1)
                    })
            if summary:
                sum_df = pd.DataFrame(summary)
                pivot = sum_df.pivot_table(
                    index="Team", columns="Tournament",
                    values="Win %", aggfunc="mean"
                ).fillna(0).round(1)
                st.dataframe(pivot, use_container_width=True)
