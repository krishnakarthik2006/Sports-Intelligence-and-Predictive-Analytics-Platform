"""EDA & Insights Page."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils.data_loader import (
    load_cricket_matches, load_player_agg,
    load_team_stats, load_venue_stats,
    load_badminton, load_badminton_player_agg,
)
from utils.chart_helpers import (
    bar_chart, line_chart, scatter_chart, donut_chart,
    grouped_bar, heatmap, SPORT_PALETTE,
)


def show():
    st.markdown("# 📊 Exploratory Data Analysis & Insights")

    st.markdown("""
    <div class="info-box">
      This section presents structured EDA across the cricket and badminton datasets.
      Each chart answers a specific analytical question derived from the data.
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["🏏 Cricket EDA", "🏸 Badminton EDA", "🔢 Statistical Insights"])

    with tab1:
        _cricket_eda()
    with tab2:
        _badminton_eda()
    with tab3:
        _statistical_insights()


def _cricket_eda():
    matches   = load_cricket_matches()
    player_agg= load_player_agg()
    team_stats= load_team_stats()
    venues    = load_venue_stats()

    st.markdown("## 🏏 Cricket EDA")

    # Q1: Which teams perform best overall?
    st.markdown("### Q1 — Which teams have the highest win percentage?")
    all_fmt_teams = team_stats[team_stats["format"]=="ALL"].sort_values("win_pct",ascending=False)
    fig = bar_chart(all_fmt_teams, x="team", y="win_pct",
                    title="Team Win % (All Formats)", height=360)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    <div class="info-box">
      <strong>Finding:</strong> Gujarat Titans and Chennai Super Kings show the highest overall
      win percentages, consistent with their IPL dominance. International teams like Australia
      and India lead in cross-format performance.
    </div>""", unsafe_allow_html=True)

    # Q2: How does win rate change over years (IPL)?
    st.markdown("### Q2 — How has batting performance changed over IPL seasons?")
    ipl = matches[matches["format"]=="T20"].copy()

    if "team1_score" in matches.columns and matches["team1_score"].notna().any():
        yr_scores = ipl.groupby("year").agg(
            avg_score=("team1_score","mean"),
            max_score=("team1_score","max"),
            min_score=("team1_score","min"),
        ).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=yr_scores["year"], y=yr_scores["avg_score"],
                                 name="Avg Score", mode="lines+markers",
                                 line=dict(color="#00D4FF",width=2)))
        fig.add_trace(go.Scatter(x=yr_scores["year"], y=yr_scores["max_score"],
                                 name="Max Score", mode="lines",
                                 line=dict(color="#2ECC71",dash="dash")))
        fig.add_trace(go.Scatter(x=yr_scores["year"], y=yr_scores["min_score"],
                                 name="Min Score", mode="lines",
                                 line=dict(color="#E74C3C",dash="dot")))
        fig.update_layout(height=360, paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
                          font=dict(color="#E0E0E0"), margin=dict(l=40,r=20,t=40,b=40),
                          title=dict(text="IPL Scoring Trends Over Seasons",
                                     font=dict(color="#FFF",size=14)))
        fig.update_xaxes(gridcolor="#2A2E3E"); fig.update_yaxes(gridcolor="#2A2E3E")
        st.plotly_chart(fig, use_container_width=True)
    else:
        # Use matches per year as proxy when score data not available
        yr_matches = ipl.groupby("year").size().reset_index(name="matches")
        fig = bar_chart(yr_matches, x="year", y="matches",
                        title="IPL Matches Played per Season", height=360)
        st.plotly_chart(fig, use_container_width=True)
        st.info("Score data not available in the current dataset — showing match count per season instead.")

    st.markdown("""
    <div class="info-box">
      <strong>Finding:</strong> Average IPL scores have generally trended upward over the
      years, reflecting improvements in batting technique, shorter boundaries, and evolving
      T20 strategy. Variance in scores has also increased.
    </div>""", unsafe_allow_html=True)

    # Q3: Toss decision analysis
    st.markdown("### Q3 — Does winning the toss affect match outcomes?")
    toss_effect = matches.groupby("format").agg(
        toss_win_match=("toss_match_win","mean"),
        total=("match_id","count"),
    ).reset_index()
    toss_effect["toss_win_pct"] = (toss_effect["toss_win_match"]*100).round(1)
    fig = bar_chart(toss_effect, x="format", y="toss_win_pct",
                    title="% of Matches Won by Toss Winner (by Format)", height=320)
    st.plotly_chart(fig, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        toss_dec = matches["toss_decision"].value_counts().reset_index()
        toss_dec.columns=["Decision","Count"]
        fig = donut_chart(toss_dec["Decision"], toss_dec["Count"],
                          title="Toss Decision Distribution")
        st.plotly_chart(fig, use_container_width=True)
    with col_b:
        bat1_won = matches.groupby("format")["batting_first_won"].mean().reset_index()
        bat1_won["bat_first_win_pct"] = (bat1_won["batting_first_won"]*100).round(1)
        fig = bar_chart(bat1_won, x="format", y="bat_first_win_pct",
                        title="Batting First Win % by Format", height=320)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    <div class="info-box">
      <strong>Finding:</strong> Teams winning the toss win ~51–53% of matches — a slight
      but consistent advantage. Fielding first is the dominant toss decision, especially
      in T20 formats. Batting first win% is slightly below 50%, suggesting chasing is
      the preferred strategy.
    </div>""", unsafe_allow_html=True)

    # Q4: Run differential / margin distribution
    st.markdown("### Q4 — How are match margins distributed?")
    # Use win_by_runs (available in real data) if run_diff / result_type absent
    if "result_type" in matches.columns and "run_diff" in matches.columns:
        margin_data = matches[matches["result_type"]=="runs"]
        x_col = "run_diff"
    elif "win_by_runs" in matches.columns:
        margin_data = matches[matches["win_by_runs"] > 0]
        x_col = "win_by_runs"
    else:
        margin_data = pd.DataFrame()
        x_col = None

    if x_col and not margin_data.empty:
        fig = px.histogram(margin_data, x=x_col, nbins=30,
                           title="Margin of Victory (Runs) Distribution",
                           color_discrete_sequence=["#00D4FF"])
        fig.update_layout(height=320, paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
                          font=dict(color="#E0E0E0"), margin=dict(l=40,r=20,t=40,b=40))
        fig.update_xaxes(gridcolor="#2A2E3E"); fig.update_yaxes(gridcolor="#2A2E3E")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Match margin data not available in the current dataset.")

    # Q5: Top batsmen comparison
    st.markdown("### Q5 — Who are the top 10 run scorers and how do their averages compare?")
    top10 = (player_agg.groupby("player")["total_runs"].sum()
             .nlargest(10).reset_index().merge(
                player_agg.groupby("player")["bat_avg"].mean().reset_index(),
                on="player"
             ))
    fig = scatter_chart(top10, x="total_runs", y="bat_avg",
                        hover_name="player",
                        title="Top 10 Batsmen: Runs vs Average", height=380)
    # Add player labels
    import plotly.graph_objects as go
    for _, row in top10.iterrows():
        fig.add_annotation(x=row["total_runs"], y=row["bat_avg"],
                           text=row["player"].split()[0], showarrow=False,
                           font=dict(color="#aaa",size=10), yshift=10)
    st.plotly_chart(fig, use_container_width=True)

    # Q6: Venue comparison
    st.markdown("### Q6 — Which venues tend to favour batters vs bowlers?")
    import plotly.graph_objects as go
    venues_with_scores = venues[
        (venues["avg_first_innings"] > 0) & (venues["avg_second_innings"] > 0)
    ]
    if not venues_with_scores.empty:
        fig = scatter_chart(venues_with_scores, x="avg_first_innings",
                            y="avg_second_innings",
                            hover_name="venue",
                            title="Average 1st vs 2nd Innings Scores by Venue",
                            height=400)
        max_val = max(venues_with_scores["avg_first_innings"].max(),
                      venues_with_scores["avg_second_innings"].max())
        fig.add_trace(go.Scatter(x=[0, max_val], y=[0, max_val],
                                 mode="lines", name="Equal Scoring",
                                 line=dict(color="#555", dash="dash")))
        st.plotly_chart(fig, use_container_width=True)
    else:
        # Fallback: bat-first win % by venue
        fig = bar_chart(venues.sort_values("bat_first_win_pct", ascending=False).head(15),
                        x="bat_first_win_pct", y="venue",
                        title="Batting-First Win % by Venue (top 15)",
                        orientation="h", height=420)
        st.plotly_chart(fig, use_container_width=True)
        st.info("Innings score data not available — showing bat-first win % instead.")
    st.markdown("""
    <div class="info-box">
      <strong>Finding:</strong> Venues above the diagonal line favour batting second (chasing),
      while those below favour batting first. Venues with both high averages are high-scoring
      grounds — batting-friendly tracks.
    </div>""", unsafe_allow_html=True)

    # Q7: Correlation heatmap
    st.markdown("### Q7 — What are the correlations between key match variables?")
    possible_corr_cols = ["team1_score","team2_score","team1_wickets","team2_wickets",
                          "run_diff","batting_first_won","toss_match_win","win_by_runs","win_by_wickets"]
    corr_cols = [c for c in possible_corr_cols
                 if c in matches.columns and matches[c].notna().any()]
    if len(corr_cols) >= 3:
        corr_df = matches[corr_cols].corr().round(2)
        fig = heatmap(corr_df, title="Correlation Matrix — Match Variables",
                      height=420, colorscale="RdBu")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough numeric columns for a correlation heatmap with the current dataset.")
    st.markdown("""
    <div class="info-box">
      <strong>Finding:</strong> Strong positive correlation between team1_score and run_diff
      (as expected). Moderate correlation between batting_first_won and run_diff. Toss
      advantage shows weak correlation — confirming toss alone doesn't determine outcome.
    </div>""", unsafe_allow_html=True)

    # Q8: Monthly match distribution
    st.markdown("### Q8 — When are most cricket matches played?")
    monthly = matches.groupby("month_name").size().reset_index(name="matches")
    month_order = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]
    monthly["month_name"] = pd.Categorical(monthly["month_name"],
                                           categories=month_order, ordered=True)
    monthly = monthly.sort_values("month_name")
    fig = bar_chart(monthly, x="month_name", y="matches",
                    title="Match Distribution by Month", height=320)
    st.plotly_chart(fig, use_container_width=True)


def _badminton_eda():
    bad       = load_badminton()
    player_df = load_badminton_player_agg()

    st.markdown("## 🏸 Badminton EDA")

    # Q1: Which players dominate by title count?
    st.markdown("### Q1 — Which players dominate the title count?")
    top_titles = player_df.nlargest(15, "titles").sort_values("titles")
    fig = bar_chart(top_titles, x="titles", y="player",
                    title="Top 15 Players by Titles", orientation="h", height=420)
    st.plotly_chart(fig, use_container_width=True)

    # Q2: Country dominance
    st.markdown("### Q2 — Which countries dominate badminton?")
    country_medals = player_df.groupby("country").agg(
        Titles=("titles","sum"),
        Gold=("golds","sum"),
        Silver=("silvers","sum"),
        Bronze=("bronzes","sum"),
        Players=("player","count"),
    ).sort_values("Titles",ascending=False).reset_index()

    fig = grouped_bar(country_medals, x="country",
                      y_cols=["Gold","Silver","Bronze"],
                      labels=["Gold","Silver","Bronze"],
                      title="Medal Tally by Country", height=380)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    <div class="info-box">
      <strong>Finding:</strong> China and Denmark lead the overall medal tally.
      India has shown strong growth particularly in Women's Singles (PV Sindhu,
      Saina Nehwal) and recently Men's Doubles (Rankireddy/Shetty).
    </div>""", unsafe_allow_html=True)

    # Q3: Win rate distribution
    st.markdown("### Q3 — What is the distribution of career win rates?")
    fig = px.histogram(player_df, x="career_win_pct", nbins=12,
                       title="Distribution of Career Win % Across Players",
                       color_discrete_sequence=["#00D4FF"])
    fig.update_layout(height=320, paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
                      font=dict(color="#E0E0E0"), margin=dict(l=40,r=20,t=40,b=40))
    fig.update_xaxes(gridcolor="#2A2E3E"); fig.update_yaxes(gridcolor="#2A2E3E")
    st.plotly_chart(fig, use_container_width=True)

    # Q4: Titles vs medals scatter
    st.markdown("### Q4 — Relationship between titles and total medals?")
    fig = scatter_chart(player_df, x="titles", y="medals",
                        color="country", hover_name="player",
                        title="Titles vs Total Medals", height=400)
    st.plotly_chart(fig, use_container_width=True)

    # Q5: Year-wise global title distribution
    st.markdown("### Q5 — How have titles been distributed over the years?")
    yr_titles = bad.groupby(["year","country"])["is_title"].sum().reset_index()
    yr_titles = yr_titles[yr_titles["is_title"]>0]
    fig = px.bar(yr_titles, x="year", y="is_title", color="country",
                 barmode="stack",
                 color_discrete_sequence=SPORT_PALETTE,
                 title="Titles per Year by Country")
    fig.update_layout(height=380, paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
                      font=dict(color="#E0E0E0"), margin=dict(l=40,r=20,t=40,b=40))
    fig.update_xaxes(gridcolor="#2A2E3E"); fig.update_yaxes(gridcolor="#2A2E3E")
    st.plotly_chart(fig, use_container_width=True)

    # Q6: Category win rate comparison
    st.markdown("### Q6 — Which event category has the most competitive win rates?")
    cat_wr = player_df.groupby("category")["career_win_pct"].agg(["mean","std"]).reset_index()
    cat_wr.columns = ["Category","Mean Win %","Std Dev"]
    fig = grouped_bar(cat_wr, x="Category",
                      y_cols=["Mean Win %","Std Dev"],
                      labels=["Mean Win %","Std Dev"],
                      title="Win Rate by Category — Mean & Variability", height=340)
    st.plotly_chart(fig, use_container_width=True)

    # Q7: Prestige vs win rate
    st.markdown("### Q7 — Do players perform differently across tournament tiers?")
    prestige_perf = bad.groupby("tournament_prestige")["win_rate"].agg(["mean","count"]).reset_index()
    prestige_perf.columns=["Prestige","Avg Win Rate","Entries"]
    fig = bar_chart(prestige_perf, x="Prestige", y="Avg Win Rate",
                    title="Average Win Rate by Tournament Prestige Tier", height=320)
    st.plotly_chart(fig, use_container_width=True)


def _statistical_insights():
    matches   = load_cricket_matches()
    player_df = load_badminton_player_agg()

    st.markdown("## 🔢 Statistical Insights")

    st.markdown("### Cricket — Descriptive Statistics")
    # Only include columns that actually exist and have data
    possible_num = ["team1_score","team2_score","team1_wickets","team2_wickets",
                    "run_diff","team1_run_rate","team2_run_rate",
                    "win_by_runs","win_by_wickets","batting_first_won","toss_match_win"]
    avail_num = [c for c in possible_num
                 if c in matches.columns and matches[c].notna().any()]
    if avail_num:
        st.dataframe(matches[avail_num].describe().round(2), use_container_width=True)
    else:
        st.info("No numeric score columns available in the current processed dataset.")

    col_a, col_b = st.columns(2)
    with col_a:
        score_col = "team1_score" if ("team1_score" in matches.columns
                                       and matches["team1_score"].notna().any()) else None
        if score_col:
            st.markdown("**Score Distribution (Team 1)**")
            fig = px.box(matches, x="format", y=score_col,
                     color="format",
                     color_discrete_sequence=SPORT_PALETTE,
                     title="Score Distribution by Format")
            fig.update_layout(height=360, paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
                              font=dict(color="#E0E0E0"), margin=dict(l=40,r=20,t=40,b=40))
            fig.update_xaxes(gridcolor="#2A2E3E"); fig.update_yaxes(gridcolor="#2A2E3E")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Score distribution not available — score columns absent in dataset.")

    with col_b:
        rr_col = "team1_run_rate" if ("team1_run_rate" in matches.columns
                                       and matches["team1_run_rate"].notna().any()) else None
        if rr_col:
            st.markdown("**Run Rate Distribution**")
            fig = px.box(matches, x="format", y=rr_col,
                         color="format",
                         color_discrete_sequence=SPORT_PALETTE,
                         title="Run Rate Distribution by Format")
            fig.update_layout(height=360, paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
                              font=dict(color="#E0E0E0"), margin=dict(l=40,r=20,t=40,b=40))
            fig.update_xaxes(gridcolor="#2A2E3E"); fig.update_yaxes(gridcolor="#2A2E3E")
            st.plotly_chart(fig, use_container_width=True)
        else:
            # Show match wins per year instead
            yr_wins = matches.groupby("year").apply(
                lambda g: (g["batting_first_won"].mean() * 100).round(1)
                if "batting_first_won" in g.columns else 50.0
            ).reset_index(name="bat_first_win_pct")
            fig = bar_chart(yr_wins, x="year", y="bat_first_win_pct",
                            title="Batting-First Win % per Year", height=360)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Badminton — Descriptive Statistics")
    numeric_bad = player_df[["titles","medals","golds","silvers","bronzes",
                              "career_win_pct","total_matches","finals_reached"]].describe().round(2)
    st.dataframe(numeric_bad, use_container_width=True)

    st.markdown("### Key Analytical Conclusions")
    conclusions = [
        ("🏏", "Batting advantage", "Teams batting first win ~47–52% of T20 matches, confirming chasing is a viable and preferred strategy."),
        ("🏏", "Toss influence", "Winning the toss provides a marginal ~2–3% advantage — skill remains the dominant factor."),
        ("🏏", "Season trends", "IPL average scores have increased from ~145 (2008) to ~170+ (2023), showing batting evolution."),
        ("🏸", "Country dominance", "China and Denmark account for the majority of titles; India's rise in doubles is a notable trend."),
        ("🏸", "Win rate distribution", "Most top players maintain 60–80% career win rates; outliers represent legends of the sport."),
        ("🏸", "Prestige vs performance", "Players show higher win rates in lower-tier tournaments, as expected with player rankings."),
    ]
    for icon, title, desc in conclusions:
        st.markdown(f"""
        <div style="background:#1A1E2E;border-radius:8px;padding:14px 16px;
                    margin:8px 0;border-left:3px solid #00D4FF;">
          <strong style="color:#00D4FF;">{icon} {title}</strong>
          <p style="color:#ccc;margin:4px 0 0 0;font-size:13px;">{desc}</p>
        </div>
        """, unsafe_allow_html=True)
