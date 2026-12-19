"""Data Pipeline — Preprocessing & Wrangling demonstration page."""

import os
import streamlit as st
import pandas as pd
from utils.data_loader import load_preprocessing_log, load_cricket_matches, load_player_stats
import plotly.graph_objects as go
from utils.chart_helpers import bar_chart, SPORT_PALETTE


def show():
    st.markdown("# 🧪 Data Pipeline — Preprocessing & Wrangling")

    st.markdown("""
    <div class="info-box">
      This page documents every preprocessing and wrangling step applied to the datasets.
      It demonstrates the full data pipeline from raw CSV files to clean, analysis-ready data.
    </div>
    """, unsafe_allow_html=True)

    # ── Load log ──────────────────────────────────────────────────────────────
    log_df = load_preprocessing_log()

    # ── Summary KPIs ──────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Pipeline Summary</p>',
                unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Steps",    len(log_df))
    c2.metric("Datasets Processed", log_df["dataset"].nunique())
    c3.metric("Steps with Removals",
              int((log_df["records_removed"].fillna(0) > 0).sum()))
    c4.metric("Total Records Removed",
              int(log_df["records_removed"].fillna(0).sum()))

    # ── Full log table ────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Complete Preprocessing Log</p>',
                unsafe_allow_html=True)

    # Colour code by step type
    step_colors = {
        "Load":                "#00D4FF",
        "Type Correction":     "#9B59B6",
        "Missing Values":      "#E74C3C",
        "Duplicates":          "#E67E22",
        "Invalid Records":     "#C0392B",
        "Validation":          "#F39C12",
        "Feature Engineering": "#2ECC71",
        "Aggregation":         "#3498DB",
        "Load & Merge":        "#1ABC9C",
    }

    log_display = log_df.copy()
    log_display["records_removed"] = log_display["records_removed"].fillna(0).astype(int)

    # Build styled HTML table
    table_html = """
    <table style="width:100%;border-collapse:collapse;font-size:13px;">
      <tr style="background:#1A1E2E;">
        <th style="padding:10px;color:#888;text-align:left;">#</th>
        <th style="padding:10px;color:#888;text-align:left;">Dataset</th>
        <th style="padding:10px;color:#888;text-align:left;">Step</th>
        <th style="padding:10px;color:#888;text-align:left;">Description</th>
        <th style="padding:10px;color:#888;text-align:right;">Before</th>
        <th style="padding:10px;color:#888;text-align:right;">After</th>
        <th style="padding:10px;color:#888;text-align:right;">Removed</th>
      </tr>"""
    for i, row in log_display.iterrows():
        step_color = step_colors.get(row["step"], "#888")
        removed_color = "#E74C3C" if row["records_removed"] > 0 else "#888"
        table_html += f"""
      <tr style="border-bottom:1px solid #1E2235;">
        <td style="padding:8px 10px;color:#555;">{i+1}</td>
        <td style="padding:8px 10px;color:#aaa;font-family:monospace;">
          {row['dataset']}</td>
        <td style="padding:8px 10px;">
          <span style="background:{step_color}22;color:{step_color};
                       padding:2px 8px;border-radius:4px;font-size:11px;
                       font-weight:600;">{row['step']}</span>
        </td>
        <td style="padding:8px 10px;color:#ccc;">{row['description']}</td>
        <td style="padding:8px 10px;color:#888;text-align:right;">
          {int(row['records_before']) if pd.notna(row['records_before']) else '—'}</td>
        <td style="padding:8px 10px;color:#888;text-align:right;">
          {int(row['records_after']) if pd.notna(row['records_after']) else '—'}</td>
        <td style="padding:8px 10px;color:{removed_color};text-align:right;font-weight:600;">
          {row['records_removed'] if row['records_removed'] > 0 else '—'}</td>
      </tr>"""
    table_html += "</table>"
    st.markdown(table_html, unsafe_allow_html=True)

    # ── Steps by type ──────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Steps by Type</p>',
                unsafe_allow_html=True)

    step_counts = log_df["step"].value_counts().reset_index()
    step_counts.columns = ["Step","Count"]
    fig = bar_chart(step_counts, x="Step", y="Count",
                    title="Preprocessing Steps by Category", height=300)
    st.plotly_chart(fig, use_container_width=True)

    # ── Feature engineering details ────────────────────────────────────────────
    st.markdown('<p class="section-header">Feature Engineering Details</p>',
                unsafe_allow_html=True)

    fe_tabs = st.tabs(["🏏 Cricket Matches", "👤 Player Stats", "🏸 Badminton"])

    with fe_tabs[0]:
        st.markdown("**New columns created from raw cricket match data:**")
        fe_cricket = [
            ("year",               "Extracted from match date",             "dt.year"),
            ("month",              "Extracted from match date",             "dt.month"),
            ("month_name",         "Short month name (Jan, Feb…)",          "dt.strftime('%b')"),
            ("run_diff",           "team1_score − team2_score",             "Arithmetic"),
            ("total_runs",         "team1_score + team2_score",             "Arithmetic"),
            ("is_high_score",      "1 if team1_score ≥ 180 (T20 threshold)","Boolean"),
            ("toss_match_win",     "1 if toss winner = match winner",       "Boolean"),
            ("batting_first_team", "Team that batted first",                "Conditional"),
            ("batting_first_won",  "1 if batting-first team won",           "Boolean"),
            ("team1_run_rate",     "team1_score / team1_overs",             "Arithmetic"),
            ("team2_run_rate",     "team2_score / team2_overs",             "Arithmetic"),
        ]
        fe_df = pd.DataFrame(fe_cricket,
                             columns=["Feature","Description","Method"])
        st.dataframe(fe_df, use_container_width=True)

    with fe_tabs[1]:
        st.markdown("**New columns created from player-level match data:**")
        fe_player = [
            ("year",              "Extracted from match date",          "dt.year"),
            ("bat_strike_rate",   "bat_runs / bat_balls × 100",         "Arithmetic"),
            ("is_fifty",          "1 if bat_runs ≥ 50",                 "Threshold"),
            ("is_hundred",        "1 if bat_runs ≥ 100",                "Threshold"),
            ("is_duck",           "1 if runs=0 and dismissal≠not out",  "Boolean"),
            ("bat_boundary_runs", "fours×4 + sixes×6",                  "Arithmetic"),
            ("bowl_economy",      "bowl_runs / bowl_overs",             "Arithmetic"),
            ("bowl_avg",          "bowl_runs / bowl_wickets",           "Arithmetic"),
            ("is_four_wicket",    "1 if wickets ≥ 4",                   "Threshold"),
            ("is_five_wicket",    "1 if wickets ≥ 5",                   "Threshold"),
            ("allround_score",    "bat_runs/10 + wickets×5",            "Composite"),
        ]
        fe_df2 = pd.DataFrame(fe_player,
                              columns=["Feature","Description","Method"])
        st.dataframe(fe_df2, use_container_width=True)

    with fe_tabs[2]:
        st.markdown("**New columns created from badminton tournament data:**")
        fe_bad = [
            ("win_rate",        "match_wins / total_matches × 100",  "Arithmetic"),
            ("is_finalist",     "1 if round_reached = F",            "Boolean"),
            ("is_semifinalist", "1 if round_reached ∈ {SF, F}",      "Boolean"),
            ("decade",          "year // 5 × 5 (5-year period)",     "Binning"),
        ]
        fe_df3 = pd.DataFrame(fe_bad, columns=["Feature","Description","Method"])
        st.dataframe(fe_df3, use_container_width=True)

    # ── Data quality summary ───────────────────────────────────────────────────
    st.markdown('<p class="section-header">Final Dataset Quality Summary</p>',
                unsafe_allow_html=True)

    cricket = load_cricket_matches()
    players = load_player_stats()

    quality_data = [
        {"Dataset": "Cricket Matches",  "Records": len(cricket),
         "Features": cricket.shape[1],  "Null %": f"{cricket.isnull().sum().sum() / cricket.size * 100:.2f}%",
         "Duplicates": cricket.duplicated().sum()},
        {"Dataset": "Player Stats",     "Records": len(players),
         "Features": players.shape[1],  "Null %": f"{players.isnull().sum().sum() / players.size * 100:.2f}%",
         "Duplicates": players.duplicated().sum()},
    ]
    st.dataframe(pd.DataFrame(quality_data), use_container_width=True)

    # ── Data wrangling operations ──────────────────────────────────────────────
    st.markdown('<p class="section-header">Data Wrangling Operations Performed</p>',
                unsafe_allow_html=True)

    ops = [
        ("Filtering",       "Filtered matches by format, team, year, venue, tournament"),
        ("Sorting",         "Sorted by date (chronological), by win %, by runs"),
        ("Grouping",        "Grouped by team/year, player/season, venue/format"),
        ("Aggregation",     "Sum, mean, max, min, count — per team, player, venue"),
        ("Merging",         "IPL + International player stats merged via pd.concat"),
        ("Joining",         "Team stats joined with year stats on team + year"),
        ("Feature Eng.",    "11 new cricket match features, 11 player features, 4 badminton features"),
        ("Derived Columns", "Batting avg, strike rate, bowling avg, economy, win %, career span"),
        ("Date Extraction", "Year, month, month_name extracted from date column"),
        ("Rolling Stats",   "Team and venue rates use only earlier calendar dates; held-out evaluation is chronological"),
        ("Pivot Tables",    "Team × Tournament win % pivot for international analysis"),
    ]

    for op, desc in ops:
        st.markdown(f"""
        <div style="display:flex;gap:12px;align-items:flex-start;
                    border-bottom:1px solid #1E2235;padding:8px 0;">
          <span style="background:#00D4FF22;color:#00D4FF;padding:2px 10px;
                       border-radius:4px;font-size:11px;font-weight:700;
                       min-width:120px;text-align:center;margin-top:1px;">
            {op}</span>
          <span style="color:#ccc;font-size:13px;">{desc}</span>
        </div>
        """, unsafe_allow_html=True)
