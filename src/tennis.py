"""Tennis Analytics Page — Players, Grand Slams, Tournaments, Comparison."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from utils.data_loader import (
    load_tennis_results, load_tennis_player_agg,
    load_tennis_year_stats, load_tennis_slam_stats,
)
from utils.chart_helpers import (
    bar_chart, line_chart, donut_chart, grouped_bar,
    stacked_bar, scatter_chart, radar_chart, SPORT_PALETTE,
)

GRAND_SLAMS = ["Australian Open", "French Open", "Wimbledon", "US Open"]
SLAM_COLORS = {"Australian Open":"#00BFFF","French Open":"#E8630A",
               "Wimbledon":"#2ECC71","US Open":"#F1C40F"}


def show():
    st.markdown("# 🎾 Tennis Analytics")

    tab1, tab2, tab3, tab4 = st.tabs([
        "👤 Player Analytics",
        "🏆 Grand Slam Analysis",
        "📊 Tournament Insights",
        "⚖️ Compare Players",
    ])

    with tab1: _player_tab()
    with tab2: _slam_tab()
    with tab3: _tournament_tab()
    with tab4: _compare_tab()


# ─────────────────────────────────────────────────────────────────────────────
def _player_tab():
    player_agg = load_tennis_player_agg()
    year_stats = load_tennis_year_stats()
    results    = load_tennis_results()

    col1, col2 = st.columns([2, 1])
    with col1:
        all_players = sorted(player_agg["player"].unique())
        player = st.selectbox("Select Player", all_players, key="tp_player")
    with col2:
        tour_filter = st.selectbox("Tour", ["ALL","ATP","WTA"], key="tp_tour")

    prow = player_agg[player_agg["player"] == player]
    if tour_filter != "ALL":
        prow = prow[prow["tour"] == tour_filter]
    if prow.empty:
        st.warning("No data for this player/tour combination.")
        return
    prow = prow.iloc[0]

    # Header card
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#0D1B2A,#1A2E1E);border-radius:12px;
                padding:20px 28px;margin:12px 0;border:1px solid #2A3A2E;
                display:flex;gap:32px;align-items:center;">
      <div style="font-size:3rem;">🎾</div>
      <div>
        <h2 style="color:#2ECC71;margin:0;font-size:1.5rem;">{player}</h2>
        <p style="color:#888;margin:4px 0 0 0;font-size:13px;">
          {prow['country']} · {prow['tour']} · Career: {int(prow['first_year'])}–{int(prow['last_year'])}
        </p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # KPI cards
    st.markdown('<p class="section-header">Career Statistics</p>', unsafe_allow_html=True)
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    c1.metric("Titles",         int(prow["titles"]))
    c2.metric("Grand Slams",    int(prow["slam_titles"]))
    c3.metric("Finals",         int(prow["finals"]))
    c4.metric("Win %",          f"{prow['career_win_pct']:.1f}%")
    c5.metric("Matches Won",    int(prow["matches_won"]))
    c6.metric("Tournaments",    int(prow["tournaments"]))

    c7,c8,c9,_,_,_ = st.columns(6)
    c7.metric("Aces",           int(prow["total_aces"]))
    c8.metric("Career Span",    f"{int(prow['career_span'])} yrs")
    c9.metric("Titles/Year",    prow["titles_per_year"])

    # Year-wise trend
    st.markdown('<p class="section-header">Year-wise Performance</p>', unsafe_allow_html=True)
    yr = year_stats[year_stats["player"] == player].copy()
    if tour_filter != "ALL":
        yr = yr[yr["tour"] == tour_filter]

    if not yr.empty:
        col_a, col_b = st.columns(2)
        with col_a:
            fig = grouped_bar(yr, x="year", y_cols=["titles","finals"],
                              labels=["Titles","Finals"],
                              title="Titles & Finals per Year", height=320)
            st.plotly_chart(fig, use_container_width=True)
        with col_b:
            fig = line_chart(yr, x="year", y="win_pct",
                             title="Win % Trend", height=320)
            st.plotly_chart(fig, use_container_width=True)

        fig = grouped_bar(yr, x="year", y_cols=["wins","matches"],
                          labels=["Wins","Matches Played"],
                          title="Matches Played vs Won per Year", height=320)
        st.plotly_chart(fig, use_container_width=True)

    # Grand Slam breakdown
    st.markdown('<p class="section-header">Grand Slam Performance</p>', unsafe_allow_html=True)
    slam_data = results[(results["player"]==player) &
                        (results["tournament"].isin(GRAND_SLAMS))].copy()
    if not slam_data.empty:
        col_c, col_d = st.columns(2)
        with col_c:
            slam_summary = slam_data.groupby("tournament").agg(
                titles=("is_winner","sum"),
                finals=("is_finalist","sum"),
                semis=("is_semifinalist","sum"),
                apps=("year","count"),
            ).reset_index()
            fig = grouped_bar(slam_summary, x="tournament",
                              y_cols=["titles","finals","semis"],
                              labels=["Titles","Finals","Semis"],
                              title="Slam Performance Breakdown", height=340)
            st.plotly_chart(fig, use_container_width=True)

        with col_d:
            slam_titles = slam_data.groupby("tournament")["is_winner"].sum().reset_index()
            slam_titles.columns = ["Slam","Titles"]
            if slam_titles["Titles"].sum() > 0:
                fig = donut_chart(slam_titles["Slam"], slam_titles["Titles"],
                                  title="Grand Slam Titles Distribution")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No Grand Slam titles yet.")

    # Surface performance
    st.markdown('<p class="section-header">Performance by Surface</p>', unsafe_allow_html=True)
    pdata = results[results["player"]==player].copy()
    surf_perf = pdata.groupby("surface").agg(
        tournaments=("tournament","nunique"),
        titles=("is_winner","sum"),
        matches=("matches_played","sum"),
        wins=("matches_won","sum"),
    ).reset_index()
    surf_perf["win_pct"] = np.where(surf_perf["matches"]>0,
                                     (surf_perf["wins"]/surf_perf["matches"]*100).round(1),0)
    fig = grouped_bar(surf_perf, x="surface", y_cols=["titles","tournaments"],
                      labels=["Titles","Tournaments"],
                      title="Titles & Appearances by Surface", height=320)
    st.plotly_chart(fig, use_container_width=True)

    col_e, col_f = st.columns(2)
    with col_e:
        fig = bar_chart(surf_perf, x="surface", y="win_pct",
                        title="Win % by Surface", height=280)
        st.plotly_chart(fig, use_container_width=True)

    # Tournament record table
    with st.expander("📋 Full Tournament Record"):
        tourn_rec = pdata.groupby("tournament").agg(
            years=("year","nunique"),
            titles=("is_winner","sum"),
            finals=("is_finalist","sum"),
            matches=("matches_played","sum"),
            wins=("matches_won","sum"),
            surface=("surface","first"),
        ).reset_index().sort_values("titles", ascending=False)
        tourn_rec["win_pct"] = np.where(tourn_rec["matches"]>0,
                                         (tourn_rec["wins"]/tourn_rec["matches"]*100).round(1),0)
        st.dataframe(tourn_rec.reset_index(drop=True), use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
def _slam_tab():
    slam_stats = load_tennis_slam_stats()
    results    = load_tennis_results()
    player_agg = load_tennis_player_agg()

    st.markdown("## 🏆 Grand Slam Analysis")

    # Overall slam titles leaderboard
    st.markdown('<p class="section-header">Grand Slam Titles Leaderboard</p>',
                unsafe_allow_html=True)
    slam_totals = player_agg[["player","country","tour","slam_titles"]].sort_values(
        "slam_titles", ascending=False).head(15)
    col_a, col_b = st.columns(2)
    with col_a:
        fig = bar_chart(slam_totals, x="slam_titles", y="player",
                        title="All-time Grand Slam Titles",
                        orientation="h", height=420)
        st.plotly_chart(fig, use_container_width=True)
    with col_b:
        fig = donut_chart(slam_totals["player"], slam_totals["slam_titles"],
                          title="Slam Title Distribution")
        st.plotly_chart(fig, use_container_width=True)

    # Per-slam breakdown
    st.markdown('<p class="section-header">Titles per Grand Slam</p>',
                unsafe_allow_html=True)
    slam_sel = st.selectbox("Select Grand Slam", GRAND_SLAMS, key="slam_sel")
    slam_sub = slam_stats[slam_stats["tournament"]==slam_sel].sort_values(
        "titles", ascending=False).head(10)
    if not slam_sub.empty:
        fig = bar_chart(slam_sub, x="titles", y="player",
                        title=f"{slam_sel} — Most Titles",
                        orientation="h", height=360)
        st.plotly_chart(fig, use_container_width=True)

    # Year-wise slam winners
    st.markdown('<p class="section-header">Slam Winners Over the Years</p>',
                unsafe_allow_html=True)
    slam_results = results[results["is_grand_slam"]==1].copy()
    winners_yr = slam_results[slam_results["is_winner"]==1].groupby(
        ["year","tournament"])["player"].first().reset_index()

    if not winners_yr.empty:
        # Pivot: years × slams → winner
        pivot = winners_yr.pivot(index="year", columns="tournament",
                                  values="player").fillna("—").reset_index()
        st.dataframe(pivot, use_container_width=True)

    # ATP vs WTA slam titles
    st.markdown('<p class="section-header">ATP vs WTA — Slam Titles by Country</p>',
                unsafe_allow_html=True)
    atp_country = slam_results[
        (slam_results["is_winner"]==1) & (slam_results["tour"]=="ATP")
    ].groupby("country")["is_winner"].sum().reset_index()
    atp_country.columns = ["Country","ATP Slam Titles"]

    wta_country = slam_results[
        (slam_results["is_winner"]==1) & (slam_results["tour"]=="WTA")
    ].groupby("country")["is_winner"].sum().reset_index()
    wta_country.columns = ["Country","WTA Slam Titles"]

    merged = pd.merge(atp_country, wta_country, on="Country", how="outer").fillna(0)
    merged["ATP Slam Titles"] = merged["ATP Slam Titles"].astype(int)
    merged["WTA Slam Titles"] = merged["WTA Slam Titles"].astype(int)
    merged["Total"] = merged["ATP Slam Titles"] + merged["WTA Slam Titles"]
    merged = merged.sort_values("Total", ascending=False)

    fig = grouped_bar(merged, x="Country",
                      y_cols=["ATP Slam Titles","WTA Slam Titles"],
                      labels=["ATP","WTA"],
                      title="Grand Slam Titles by Country (ATP+WTA)", height=380)
    st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
def _tournament_tab():
    results    = load_tennis_results()
    player_agg = load_tennis_player_agg()

    st.markdown("## 📊 Tournament Insights")

    col1, col2 = st.columns([1.5, 1])
    with col1:
        all_tourns = sorted(results["tournament"].unique())
        sel_tourn  = st.selectbox("Tournament", all_tourns, key="tt_tourn")
    with col2:
        surface = results[results["tournament"]==sel_tourn]["surface"].iloc[0] \
                  if not results[results["tournament"]==sel_tourn].empty else "—"
        prestige= results[results["tournament"]==sel_tourn]["prestige"].iloc[0] \
                  if not results[results["tournament"]==sel_tourn].empty else "—"
        st.markdown(f"""
        <div style="background:#1A1E2E;border-radius:8px;padding:12px 18px;
                    margin-top:22px;display:flex;gap:24px;">
          <div><p style="color:#888;font-size:11px;margin:0;">SURFACE</p>
               <p style="color:#2ECC71;font-weight:700;margin:2px 0;">{surface}</p></div>
          <div><p style="color:#888;font-size:11px;margin:0;">PRESTIGE TIER</p>
               <p style="color:#FFD700;font-weight:700;margin:2px 0;">{prestige}/5</p></div>
        </div>""", unsafe_allow_html=True)

    sub = results[results["tournament"]==sel_tourn].copy()
    if sub.empty:
        st.info("No data for this tournament.")
        return

    # KPIs
    st.markdown('<p class="section-header">Tournament Overview</p>', unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Editions",    sub["year"].nunique())
    c2.metric("Players",     sub["player"].nunique())
    c3.metric("Total Matches", int(sub["matches_played"].sum()))
    c4.metric("Unique Winners",
              int(sub[sub["is_winner"]==1]["player"].nunique()))

    # Top performers
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<p class="section-header">Most Titles</p>', unsafe_allow_html=True)
        top_titles = sub.groupby("player")["is_winner"].sum().nlargest(10).reset_index()
        top_titles.columns = ["Player","Titles"]
        fig = bar_chart(top_titles, x="Titles", y="Player",
                        title=f"Most Titles at {sel_tourn}",
                        orientation="h", height=360)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown('<p class="section-header">Best Win Rate</p>', unsafe_allow_html=True)
        win_rate = sub.groupby("player").agg(
            matches=("matches_played","sum"),
            wins=("matches_won","sum"),
        ).reset_index()
        win_rate = win_rate[win_rate["matches"] >= 3]  # min 3 matches
        win_rate["win_pct"] = (win_rate["wins"]/win_rate["matches"]*100).round(1)
        top_wr = win_rate.nlargest(10,"win_pct")
        fig = bar_chart(top_wr, x="win_pct", y="player",
                        title=f"Best Win % at {sel_tourn} (min 3 matches)",
                        orientation="h", height=360)
        st.plotly_chart(fig, use_container_width=True)

    # Year-wise participation
    st.markdown('<p class="section-header">Participation Over the Years</p>',
                unsafe_allow_html=True)
    yr_part = sub.groupby("year").agg(
        players=("player","nunique"),
        matches=("matches_played","sum"),
        titles_given=("is_winner","sum"),
    ).reset_index()
    fig = grouped_bar(yr_part, x="year", y_cols=["players","matches"],
                      labels=["Players","Matches"],
                      title=f"{sel_tourn} — Participation per Year", height=320)
    st.plotly_chart(fig, use_container_width=True)

    # Round distribution
    st.markdown('<p class="section-header">Round Reached Distribution</p>',
                unsafe_allow_html=True)
    rr = sub["round_reached"].value_counts().reset_index()
    rr.columns = ["Round","Count"]
    round_order = ["R128","R64","R32","R16","QF","SF","F"]
    rr["Round"] = pd.Categorical(rr["Round"], categories=round_order, ordered=True)
    rr = rr.sort_values("Round")
    fig = bar_chart(rr, x="Round", y="Count",
                    title="Player Exit Round Distribution", height=300)
    st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
def _compare_tab():
    player_agg = load_tennis_player_agg()
    year_stats = load_tennis_year_stats()

    all_players = sorted(player_agg["player"].unique())
    col1, col2 = st.columns(2)
    with col1: p1 = st.selectbox("Player 1", all_players, index=0, key="tc_p1")
    with col2: p2 = st.selectbox("Player 2", all_players,
                                   index=min(1,len(all_players)-1), key="tc_p2")

    def gp(name):
        r = player_agg[player_agg["player"]==name]
        if r.empty: return None
        r = r.iloc[0]
        return {"player":name,"country":r["country"],"tour":r["tour"],
                "titles":int(r["titles"]),"slams":int(r["slam_titles"]),
                "finals":int(r["finals"]),"semis":int(r["semis"]),
                "win_pct":float(r["career_win_pct"]),
                "matches":int(r["matches_played"]),"wins":int(r["matches_won"]),
                "aces":int(r["total_aces"]),"dfs":int(r["total_dfs"]),
                "span":int(r["career_span"]),"tpy":float(r["titles_per_year"])}

    s1=gp(p1); s2=gp(p2)
    if not s1 or not s2: st.warning("No data."); return

    # Player header cards
    col_p1, col_p2 = st.columns(2)
    for col, s, color in [(col_p1,s1,"#00D4FF"),(col_p2,s2,"#FF6B35")]:
        with col:
            st.markdown(f"""
            <div style="background:#1A1E2E;border-radius:10px;padding:18px;
                        border-top:4px solid {color};text-align:center;">
              <h3 style="color:{color};margin:0 0 4px 0;">{s['player']}</h3>
              <p style="color:#888;margin:0;font-size:13px;">
                {s['country']} · {s['tour']}</p>
            </div>""", unsafe_allow_html=True)

    st.markdown("")

    # Stats table
    metrics = [
        ("Titles",         s1["titles"],   s2["titles"],   True),
        ("Grand Slams",    s1["slams"],    s2["slams"],    True),
        ("Finals",         s1["finals"],   s2["finals"],   True),
        ("Semi-Finals",    s1["semis"],    s2["semis"],    True),
        ("Win %",          s1["win_pct"],  s2["win_pct"],  True),
        ("Matches Won",    s1["wins"],     s2["wins"],     True),
        ("Total Aces",     s1["aces"],     s2["aces"],     True),
        ("Career Span",    s1["span"],     s2["span"],     True),
        ("Titles/Year",    s1["tpy"],      s2["tpy"],      True),
    ]

    html = f"""<table style="width:100%;border-collapse:collapse;font-size:14px;">
      <tr style="background:#1A1E2E;text-align:center;">
        <th style="padding:10px;color:#00D4FF;">{p1}</th>
        <th style="padding:10px;color:#aaa;">Stat</th>
        <th style="padding:10px;color:#FF6B35;">{p2}</th>
      </tr>"""
    for label,v1,v2,higher in metrics:
        c1_="#2ECC71" if v1>v2 else ("#E74C3C" if v1<v2 else "#888")
        c2_="#2ECC71" if v2>v1 else ("#E74C3C" if v2<v1 else "#888")
        html += f"""<tr style="border-bottom:1px solid #2A2E3E;text-align:center;">
          <td style="padding:9px;color:{c1_};font-weight:600;">{v1}</td>
          <td style="padding:9px;color:#ccc;">{label}</td>
          <td style="padding:9px;color:{c2_};font-weight:600;">{v2}</td>
        </tr>"""
    html += "</table>"
    st.markdown(html, unsafe_allow_html=True)
    st.markdown("")

    # Radar
    mx_t = max(s1["titles"],s2["titles"],1)
    mx_s = max(s1["slams"], s2["slams"], 1)
    mx_w = max(s1["win_pct"],s2["win_pct"],1)
    mx_a = max(s1["aces"],  s2["aces"],  1)
    mx_f = max(s1["finals"],s2["finals"],1)

    def n(v,m): return round(v/m*100,1) if m>0 else 0
    cats_r = ["Titles","Grand Slams","Win %","Aces","Finals"]
    rv1 = [n(s1["titles"],mx_t),n(s1["slams"],mx_s),n(s1["win_pct"],mx_w),
           n(s1["aces"],mx_a),n(s1["finals"],mx_f)]
    rv2 = [n(s2["titles"],mx_t),n(s2["slams"],mx_s),n(s2["win_pct"],mx_w),
           n(s2["aces"],mx_a),n(s2["finals"],mx_f)]

    fig = radar_chart(cats_r,[rv1,rv2],[p1,p2],title="Player Radar Comparison")
    st.plotly_chart(fig, use_container_width=True)

    # Year-wise title comparison
    yp1 = year_stats[year_stats["player"]==p1][["year","titles"]].rename(columns={"titles":p1})
    yp2 = year_stats[year_stats["player"]==p2][["year","titles"]].rename(columns={"titles":p2})
    merged = pd.merge(yp1, yp2, on="year", how="outer").fillna(0).sort_values("year")

    if not merged.empty:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=merged["year"], y=merged[p1], name=p1,
                                   mode="lines+markers",
                                   line=dict(color=SPORT_PALETTE[0],width=2)))
        fig2.add_trace(go.Scatter(x=merged["year"], y=merged[p2], name=p2,
                                   mode="lines+markers",
                                   line=dict(color=SPORT_PALETTE[1],width=2)))
        fig2.update_layout(height=340, paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
                            font=dict(color="#E0E0E0"), margin=dict(l=40,r=20,t=40,b=40),
                            title=dict(text="Titles per Year Comparison",
                                       font=dict(color="#FFF",size=14)))
        fig2.update_xaxes(gridcolor="#2A2E3E"); fig2.update_yaxes(gridcolor="#2A2E3E")
        st.plotly_chart(fig2, use_container_width=True)
