"""Badminton – Overview & Tournament Analytics Page."""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from utils.data_loader import (
    load_badminton, load_badminton_tournament_stats,
    load_badminton_player_agg, load_badminton_year_stats,
)
from utils.chart_helpers import (
    bar_chart, line_chart, donut_chart, grouped_bar,
    stacked_bar, SPORT_PALETTE,
)


def show():
    st.markdown("# 🏸 Badminton — Overview & Tournament Analytics")

    bad       = load_badminton()
    tourn_df  = load_badminton_tournament_stats()
    player_df = load_badminton_player_agg()
    year_df   = load_badminton_year_stats()

    # ── Global KPIs ────────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Dataset Overview</p>',
                unsafe_allow_html=True)
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Total Records",     f"{len(bad):,}")
    c2.metric("Players",           player_df["player"].nunique())
    c3.metric("Tournaments",       bad["tournament"].nunique())
    c4.metric("Years Covered",     f"{int(bad['year'].min())} – {int(bad['year'].max())}")
    c5.metric("Countries",         player_df["country"].nunique())

    # ── Events breakdown ──────────────────────────────────────────────────────
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<p class="section-header">Records by Event Category</p>',
                    unsafe_allow_html=True)
        cat_counts = bad["category"].value_counts().reset_index()
        cat_counts.columns = ["Category","Records"]
        fig = donut_chart(cat_counts["Category"], cat_counts["Records"],
                          title="Distribution by Event Category")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown('<p class="section-header">Records by Country</p>',
                    unsafe_allow_html=True)
        cty = player_df.groupby("country")[["titles","medals"]].sum().reset_index()
        cty = cty.sort_values("titles", ascending=False)
        fig = bar_chart(cty, x="country", y="titles",
                        title="Total Titles by Country", height=350)
        st.plotly_chart(fig, use_container_width=True)

    # ── Medals breakdown by country ────────────────────────────────────────────
    st.markdown('<p class="section-header">Medal Tally by Country</p>',
                unsafe_allow_html=True)
    medals_by_country = player_df.groupby("country").agg(
        Gold=("golds","sum"),
        Silver=("silvers","sum"),
        Bronze=("bronzes","sum"),
        Total=("medals","sum"),
    ).sort_values("Gold", ascending=False).reset_index()

    fig = stacked_bar(medals_by_country, x="country",
                      y_cols=["Gold","Silver","Bronze"],
                      labels=["Gold","Silver","Bronze"],
                      title="Medal Tally by Country", height=380)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(medals_by_country, use_container_width=True)

    # ── Category filter ────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Category Analytics</p>',
                unsafe_allow_html=True)

    cat_sel = st.selectbox("Select Event Category",
                           sorted(bad["category"].unique()))

    cat_data = bad[bad["category"] == cat_sel].copy()
    cat_players = player_df[player_df["category"] == cat_sel].copy()

    col_c, col_d = st.columns(2)
    with col_c:
        top_titles = cat_players.nlargest(10, "titles")[["player","titles","medals","country"]]
        fig = bar_chart(top_titles, x="titles", y="player",
                        title=f"{cat_sel} — Top Players by Titles",
                        orientation="h", height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col_d:
        top_medals = cat_players.nlargest(10, "medals")[["player","medals","golds","silvers","bronzes"]]
        fig = bar_chart(top_medals, x="medals", y="player",
                        title=f"{cat_sel} — Top Players by Medals",
                        orientation="h", height=350)
        st.plotly_chart(fig, use_container_width=True)

    # ── Year-wise category performance ────────────────────────────────────────
    st.markdown('<p class="section-header">Year-wise Titles in this Category</p>',
                unsafe_allow_html=True)
    yr_cat = year_df[year_df["category"] == cat_sel].groupby("year").agg(
        titles=("titles","sum"),
        medals=("medals","sum"),
        tournaments=("tournaments","sum"),
    ).reset_index()
    if not yr_cat.empty:
        fig = grouped_bar(yr_cat, x="year",
                          y_cols=["titles","medals"],
                          labels=["Titles","Medals"],
                          title=f"{cat_sel} — Titles & Medals per Year", height=340)
        st.plotly_chart(fig, use_container_width=True)

    # ── Tournament prestige breakdown ─────────────────────────────────────────
    st.markdown('<p class="section-header">Tournament Participation by Prestige Level</p>',
                unsafe_allow_html=True)
    prestige_map = {
        1: "Tier 1 (Domestic)",
        2: "Tier 2 (Super Series)",
        3: "Tier 3 (Premier / Continental)",
        4: "Tier 4 (Major Championships)",
        5: "Tier 5 (Olympics)",
    }
    bad["prestige_label"] = bad["tournament_prestige"].map(prestige_map)
    pres_counts = bad["prestige_label"].value_counts().reset_index()
    pres_counts.columns = ["Tier","Records"]
    fig = donut_chart(pres_counts["Tier"], pres_counts["Records"],
                      title="Tournament Tier Distribution")
    st.plotly_chart(fig, use_container_width=True)

    # ── Top tournaments by entries ─────────────────────────────────────────────
    st.markdown('<p class="section-header">Most Contested Tournaments</p>',
                unsafe_allow_html=True)
    top_t = (bad.groupby("tournament")
             .agg(entries=("player","count"), titles=("is_title","sum"))
             .sort_values("entries", ascending=False)
             .head(15).reset_index())
    fig = bar_chart(top_t, x="entries", y="tournament",
                    title="Player-Tournament Entries (Top 15)",
                    orientation="h", height=420)
    st.plotly_chart(fig, use_container_width=True)
