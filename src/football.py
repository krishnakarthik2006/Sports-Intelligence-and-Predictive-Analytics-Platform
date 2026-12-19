"""Football Analytics Page — Teams, Players, Standings, Comparison."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from utils.data_loader import (
    load_football_matches, load_football_team_stats,
    load_football_team_year, load_football_player_agg,
    load_football_player_stats,
)
from utils.chart_helpers import (
    bar_chart, line_chart, donut_chart, grouped_bar,
    scatter_chart, radar_chart, SPORT_PALETTE,
)


def show():
    st.markdown("# ⚽ Football Analytics")

    tab1, tab2, tab3, tab4 = st.tabs([
        "🏟️ Team Analytics",
        "👤 Player Analytics",
        "📊 Standings & Trends",
        "⚖️ Compare",
    ])

    with tab1: _team_tab()
    with tab2: _player_tab()
    with tab3: _standings_tab()
    with tab4: _compare_tab()


# ─────────────────────────────────────────────────────────────────────────────
def _team_tab():
    matches   = load_football_matches()
    team_stats= load_football_team_stats()
    team_year = load_football_team_year()

    all_teams  = sorted(pd.unique(matches[["home_team","away_team"]].values.ravel()))
    all_comps  = ["ALL"] + sorted(matches["competition"].unique())

    col1, col2 = st.columns(2)
    with col1: team = st.selectbox("Select Team", all_teams, key="ft_team")
    with col2: comp = st.selectbox("Competition", all_comps, key="ft_comp")

    ts = team_stats[(team_stats["team"]==team) & (team_stats["competition"]==comp)]
    if ts.empty:
        st.warning("No data for this combination.")
        return
    ts = ts.iloc[0]

    st.markdown('<p class="section-header">Team Summary</p>', unsafe_allow_html=True)
    c1,c2,c3,c4,c5,c6,c7 = st.columns(7)
    c1.metric("Matches",    int(ts["matches"]))
    c2.metric("Wins",       int(ts["wins"]))
    c3.metric("Draws",      int(ts["draws"]))
    c4.metric("Losses",     int(ts["losses"]))
    c5.metric("Win %",      f"{ts['win_pct']:.1f}%")
    c6.metric("Goals For",  int(ts["goals_for"]))
    c7.metric("Goals Agst", int(ts["goals_against"]))

    c8,c9,c10,_,_,_,_ = st.columns(7)
    c8.metric("Goal Diff",    int(ts["goal_diff"]))
    c9.metric("Clean Sheets", int(ts["clean_sheets"]))
    c10.metric("Points",      int(ts["points"]))

    # Win/Draw/Loss donut
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<p class="section-header">Result Distribution</p>', unsafe_allow_html=True)
        fig = donut_chart(["Wins","Draws","Losses"],
                          [int(ts["wins"]),int(ts["draws"]),int(ts["losses"])],
                          title=f"{team} — Result Split")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown('<p class="section-header">Goals For vs Against</p>', unsafe_allow_html=True)
        fig = go.Figure(go.Bar(
            x=["Goals For","Goals Against"],
            y=[int(ts["goals_for"]), int(ts["goals_against"])],
            marker_color=["#2ECC71","#E74C3C"],
            text=[int(ts["goals_for"]), int(ts["goals_against"])],
            textposition="outside",
        ))
        fig.update_layout(height=320, paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
                          font=dict(color="#E0E0E0"), margin=dict(l=40,r=20,t=40,b=40))
        fig.update_yaxes(gridcolor="#2A2E3E")
        st.plotly_chart(fig, use_container_width=True)

    # Year-wise trend
    st.markdown('<p class="section-header">Year-wise Performance</p>', unsafe_allow_html=True)
    ty = team_year[team_year["team"]==team].copy()
    if not ty.empty:
        col_c, col_d = st.columns(2)
        with col_c:
            fig = grouped_bar(ty, x="year", y_cols=["wins","draws","losses"],
                              labels=["Wins","Draws","Losses"],
                              title="Season Results", height=320)
            st.plotly_chart(fig, use_container_width=True)
        with col_d:
            fig = line_chart(ty, x="year", y="win_pct",
                             title="Win % Trend", height=320)
            st.plotly_chart(fig, use_container_width=True)

        fig = grouped_bar(ty, x="year", y_cols=["goals_for","goals_against"],
                          labels=["Goals For","Goals Against"],
                          title="Goals Per Season", height=320)
        st.plotly_chart(fig, use_container_width=True)

    # Last 10 matches
    st.markdown('<p class="section-header">Last 10 Matches</p>', unsafe_allow_html=True)
    all_tm = matches[(matches["home_team"]==team)|(matches["away_team"]==team)]
    recent = all_tm.sort_values("date", ascending=False).head(10).copy()
    if not recent.empty:
        recent["is_home"]   = recent["home_team"] == team
        recent["scored"]    = np.where(recent["is_home"], recent["home_goals"], recent["away_goals"])
        recent["conceded"]  = np.where(recent["is_home"], recent["away_goals"], recent["home_goals"])
        recent["opponent"]  = np.where(recent["is_home"], recent["away_team"], recent["home_team"])
        recent["result_lbl"]= recent.apply(
            lambda r: "W" if r["winner"]==team else ("D" if r["result"]=="Draw" else "L"), axis=1)
        recent["label"] = recent.apply(
            lambda r: f"vs {r['opponent'][:10]}\n{str(r['date'])[:10]}", axis=1)

        colors = [("#2ECC71" if r=="W" else ("#F39C12" if r=="D" else "#E74C3C"))
                  for r in recent["result_lbl"]]
        fig = go.Figure(go.Bar(
            x=recent.sort_values("date")["label"],
            y=recent.sort_values("date")["scored"],
            marker_color=colors,
            text=recent.sort_values("date")["result_lbl"],
            textposition="outside",
        ))
        fig.update_layout(
            height=320, paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
            font=dict(color="#E0E0E0"), margin=dict(l=40,r=20,t=40,b=40),
            title=dict(text="Goals Scored in Last 10 Matches",
                       font=dict(color="#FFF",size=14)),
        )
        fig.update_xaxes(gridcolor="#2A2E3E")
        fig.update_yaxes(gridcolor="#2A2E3E")
        st.plotly_chart(fig, use_container_width=True)

        disp = recent[["date","opponent","competition","scored","conceded",
                        "result_lbl","venue"]].rename(columns={
            "scored":"GF","conceded":"GA","result_lbl":"Result"})
        disp["date"] = disp["date"].astype(str).str[:10]
        st.dataframe(disp.reset_index(drop=True), use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
def _player_tab():
    player_agg   = load_football_player_agg()
    player_stats = load_football_player_stats()

    all_players = sorted(player_agg["player"].unique())
    col1, col2 = st.columns([2,1])
    with col1: player = st.selectbox("Select Player", all_players, key="fp_player")
    with col2:
        pos = player_agg[player_agg["player"]==player]["position"].iloc[0] \
              if not player_agg[player_agg["player"]==player].empty else "—"
        team = player_agg[player_agg["player"]==player]["team"].iloc[0] \
               if not player_agg[player_agg["player"]==player].empty else "—"
        st.markdown(f"""
        <div style="background:#1A1E2E;border-radius:8px;padding:12px 16px;margin-top:22px;
                    display:flex;gap:20px;">
          <div><p style="color:#888;font-size:11px;margin:0;">POSITION</p>
               <p style="color:#00D4FF;font-weight:700;margin:2px 0;">{pos}</p></div>
          <div><p style="color:#888;font-size:11px;margin:0;">CLUB</p>
               <p style="color:#FF6B35;font-weight:700;margin:2px 0;">{team}</p></div>
        </div>""", unsafe_allow_html=True)

    pa = player_agg[player_agg["player"]==player].iloc[0]

    st.markdown('<p class="section-header">Career Statistics</p>', unsafe_allow_html=True)
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    c1.metric("Matches",       int(pa["matches"]))
    c2.metric("Goals",         int(pa["goals"]))
    c3.metric("Assists",       int(pa["assists"]))
    c4.metric("G+A",           int(pa["goal_contributions"]))
    c5.metric("Goals/Match",   pa["goals_per_match"])
    c6.metric("Shot Acc %",    f"{pa['shot_accuracy']:.1f}%")

    c7,c8,c9,_,_,_ = st.columns(6)
    c7.metric("Shots",         int(pa["shots"]))
    c8.metric("Yellow Cards",  int(pa["yellow_cards"]))
    c9.metric("Red Cards",     int(pa["red_cards"]))

    # Per-match data
    pdata = player_stats[player_stats["player"]==player].copy()
    if pdata.empty:
        st.info("No per-match data available.")
        return

    pdata = pdata.sort_values("date")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<p class="section-header">Goals per Season</p>', unsafe_allow_html=True)
        yr_goals = pdata.groupby("year").agg(goals=("goals","sum"),
                                              assists=("assists","sum")).reset_index()
        fig = grouped_bar(yr_goals, x="year", y_cols=["goals","assists"],
                          labels=["Goals","Assists"],
                          title="Goals & Assists per Season", height=320)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown('<p class="section-header">Shot Accuracy Trend</p>', unsafe_allow_html=True)
        yr_acc = pdata.groupby("year").agg(
            shots=("shots","sum"),
            sot=("shots_on_target","sum"),
        ).reset_index()
        yr_acc["accuracy"] = np.where(yr_acc["shots"]>0,
                                       (yr_acc["sot"]/yr_acc["shots"]*100).round(1), 0)
        fig = line_chart(yr_acc, x="year", y="accuracy",
                         title="Shot Accuracy % per Season", height=320)
        st.plotly_chart(fig, use_container_width=True)

    # Goals distribution (0,1,2,3+)
    st.markdown('<p class="section-header">Goals per Game Distribution</p>',
                unsafe_allow_html=True)
    goal_dist = pdata["goals"].value_counts().reset_index()
    goal_dist.columns = ["Goals in Match","Matches"]
    goal_dist = goal_dist.sort_values("Goals in Match")
    fig = bar_chart(goal_dist, x="Goals in Match", y="Matches",
                    title="Goals per Game Distribution", height=300)
    st.plotly_chart(fig, use_container_width=True)

    # Last 10 matches table
    st.markdown('<p class="section-header">Recent Form — Last 10 Matches</p>',
                unsafe_allow_html=True)
    recent = pdata.sort_values("date", ascending=False).head(10)
    disp = recent[["date","competition","opponent","goals","assists",
                   "shots","minutes_played","yellow_cards","match_result"]].copy()
    disp["date"] = disp["date"].astype(str).str[:10]
    st.dataframe(disp.reset_index(drop=True), use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
def _standings_tab():
    matches   = load_football_matches()
    team_year = load_football_team_year()

    st.markdown('<p class="section-header">Season Standings Simulator</p>',
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1: comp = st.selectbox("Competition", sorted(matches["competition"].unique()), key="st_comp")
    with col2: year = st.selectbox("Season", sorted(matches["season"].unique(), reverse=True), key="st_year")

    sub = matches[(matches["competition"]==comp) & (matches["season"]==year)].copy()
    if sub.empty:
        st.info("No data for this selection.")
        return

    all_teams = pd.unique(sub[["home_team","away_team"]].values.ravel())
    table = []
    for team in all_teams:
        tm = sub[(sub["home_team"]==team)|(sub["away_team"]==team)]
        wins  = len(tm[tm["winner"]==team])
        draws = len(tm[tm["result"]=="Draw"])
        losses= len(tm) - wins - draws
        gf = int(tm[tm["home_team"]==team]["home_goals"].sum() +
                 tm[tm["away_team"]==team]["away_goals"].sum())
        ga = int(tm[tm["home_team"]==team]["away_goals"].sum() +
                 tm[tm["away_team"]==team]["home_goals"].sum())
        pts = wins*3 + draws
        table.append({"Team":team,"MP":len(tm),"W":wins,"D":draws,"L":losses,
                       "GF":gf,"GA":ga,"GD":gf-ga,"Pts":pts})

    table_df = pd.DataFrame(table).sort_values("Pts", ascending=False).reset_index(drop=True)
    table_df.index += 1  # start from 1
    table_df.index.name = "Pos"

    # Highlight top 4 / relegation zone
    def highlight_pos(row):
        idx = row.name
        n   = len(table_df)
        if idx <= 4:   return ["background-color:#1A3A1A"]*len(row)
        if idx > n-3:  return ["background-color:#3A1A1A"]*len(row)
        return [""]*len(row)

    st.dataframe(table_df.style.apply(highlight_pos, axis=1),
                 use_container_width=True, height=580)

    st.markdown("""
    <div style="display:flex;gap:16px;font-size:12px;color:#888;margin-top:6px;">
      <span style="background:#1A3A1A;padding:3px 10px;border-radius:4px;color:#2ECC71;">
        Top 4 — Champions League</span>
      <span style="background:#3A1A1A;padding:3px 10px;border-radius:4px;color:#E74C3C;">
        Bottom 3 — Relegation Zone</span>
    </div>""", unsafe_allow_html=True)

    # Top scorers this season
    st.markdown('<p class="section-header">Goal Trends This Season</p>',
                unsafe_allow_html=True)
    goal_trend = sub.groupby("date").agg(
        goals=("total_goals","sum")
    ).reset_index().sort_values("date")
    goal_trend["cumulative"] = goal_trend["goals"].cumsum()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=goal_trend["date"], y=goal_trend["cumulative"],
                             name="Cumulative Goals", mode="lines",
                             line=dict(color="#00D4FF",width=2), fill="tozeroy",
                             fillcolor="rgba(0,212,255,0.08)"))
    fig.update_layout(height=300, paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
                      font=dict(color="#E0E0E0"), margin=dict(l=40,r=20,t=40,b=40),
                      title=dict(text="Cumulative Goals Scored in Season",
                                 font=dict(color="#FFF",size=14)))
    fig.update_xaxes(gridcolor="#2A2E3E"); fig.update_yaxes(gridcolor="#2A2E3E")
    st.plotly_chart(fig, use_container_width=True)

    # Goal distribution chart
    col_e, col_f = st.columns(2)
    with col_e:
        result_counts = sub["result"].value_counts().reset_index()
        result_counts.columns = ["Result","Count"]
        fig = donut_chart(result_counts["Result"], result_counts["Count"],
                          title="Match Result Distribution")
        st.plotly_chart(fig, use_container_width=True)

    with col_f:
        goals_dist = sub["total_goals"].value_counts().sort_index().reset_index()
        goals_dist.columns = ["Total Goals","Matches"]
        fig = bar_chart(goals_dist, x="Total Goals", y="Matches",
                        title="Goals per Match Distribution", height=320)
        st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
def _compare_tab():
    team_stats = load_football_team_stats()
    matches    = load_football_matches()
    player_agg = load_football_player_agg()

    mode = st.radio("Compare", ["Teams","Players"], horizontal=True, key="fc_mode")

    if mode == "Teams":
        all_teams = sorted(pd.unique(matches[["home_team","away_team"]].values.ravel()))
        col1, col2, col3 = st.columns([1.5,1.5,1])
        with col1: t1 = st.selectbox("Team 1", all_teams, key="fc_t1", index=0)
        with col2: t2 = st.selectbox("Team 2", all_teams, key="fc_t2",
                                      index=min(1,len(all_teams)-1))
        with col3: comp = st.selectbox("Competition", ["ALL"]+sorted(matches["competition"].unique()),
                                       key="fc_comp")

        def get_team(name):
            sub = team_stats[team_stats["team"]==name]
            if comp != "ALL":
                sub = sub[sub["competition"]==comp]
            else:
                sub = sub[sub["competition"]=="ALL"]
            if sub.empty: return None
            r = sub.iloc[0]
            return {"team":name,"matches":int(r["matches"]),"wins":int(r["wins"]),
                    "draws":int(r["draws"]),"losses":int(r["losses"]),
                    "win_pct":float(r["win_pct"]),"gf":int(r["goals_for"]),
                    "ga":int(r["goals_against"]),"gd":int(r["goal_diff"]),
                    "cs":int(r["clean_sheets"]),"pts":int(r["points"]),
                    "gpm":float(r["goals_per_match"])}

        s1 = get_team(t1); s2 = get_team(t2)
        if not s1 or not s2:
            st.warning("No data for one or both teams.")
            return

        metrics = [
            ("Matches",       s1["matches"],  s2["matches"],  False),
            ("Wins",          s1["wins"],     s2["wins"],     True),
            ("Draws",         s1["draws"],    s2["draws"],    False),
            ("Losses",        s1["losses"],   s2["losses"],   False),
            ("Win %",         s1["win_pct"],  s2["win_pct"],  True),
            ("Goals For",     s1["gf"],       s2["gf"],       True),
            ("Goals Against", s1["ga"],       s2["ga"],       False),
            ("Goal Diff",     s1["gd"],       s2["gd"],       True),
            ("Clean Sheets",  s1["cs"],       s2["cs"],       True),
            ("Points",        s1["pts"],      s2["pts"],      True),
            ("Goals/Match",   s1["gpm"],      s2["gpm"],      True),
        ]

        html = f"""<table style="width:100%;border-collapse:collapse;font-size:14px;">
          <tr style="background:#1A1E2E;text-align:center;">
            <th style="padding:10px;color:#00D4FF;">{t1}</th>
            <th style="padding:10px;color:#aaa;">Stat</th>
            <th style="padding:10px;color:#FF6B35;">{t2}</th>
          </tr>"""
        for label,v1,v2,higher in metrics:
            c1_ = "#2ECC71" if (higher and v1>v2) or (not higher and v1<v2) else "#E74C3C"
            c2_ = "#2ECC71" if (higher and v2>v1) or (not higher and v2<v1) else "#E74C3C"
            if v1==v2: c1_=c2_="#888"
            html += f"""<tr style="border-bottom:1px solid #2A2E3E;text-align:center;">
              <td style="padding:9px;color:{c1_};font-weight:600;">{v1}</td>
              <td style="padding:9px;color:#ccc;">{label}</td>
              <td style="padding:9px;color:{c2_};font-weight:600;">{v2}</td>
            </tr>"""
        html += "</table>"
        st.markdown(html, unsafe_allow_html=True)
        st.markdown("")

        # Radar
        m_cats = ["Win %","Goals For","Goals Agst","Clean Sheets","Points"]
        mx = [max(s1[k],s2[k],1) for k in ["win_pct","gf","ga","cs","pts"]]
        def nrm(v,m): return round(v/m*100,1) if m>0 else 0
        rv1 = [nrm(s1["win_pct"],mx[0]), nrm(s1["gf"],mx[1]),
               nrm(max(0,100-s1["ga"]),100), nrm(s1["cs"],mx[3]), nrm(s1["pts"],mx[4])]
        rv2 = [nrm(s2["win_pct"],mx[0]), nrm(s2["gf"],mx[1]),
               nrm(max(0,100-s2["ga"]),100), nrm(s2["cs"],mx[3]), nrm(s2["pts"],mx[4])]
        fig = radar_chart(m_cats,[rv1,rv2],[t1,t2],title="Team Radar Comparison")
        st.plotly_chart(fig, use_container_width=True)

        # H2H
        h2h = matches[
            ((matches["home_team"]==t1)&(matches["away_team"]==t2)) |
            ((matches["home_team"]==t2)&(matches["away_team"]==t1))
        ]
        if not h2h.empty:
            st.markdown(f'<p class="section-header">Head-to-Head: {t1} vs {t2}</p>',
                        unsafe_allow_html=True)
            h1w = len(h2h[h2h["winner"]==t1])
            h2w = len(h2h[h2h["winner"]==t2])
            dr  = len(h2h[h2h["result"]=="Draw"])
            fig = donut_chart([t1,"Draw",t2],[h1w,dr,h2w],
                              title=f"H2H Results ({len(h2h)} matches)")
            st.plotly_chart(fig, use_container_width=True)

    else:  # Players
        all_players = sorted(player_agg["player"].unique())
        col1, col2 = st.columns(2)
        with col1: p1 = st.selectbox("Player 1", all_players, index=0, key="fp_p1")
        with col2: p2 = st.selectbox("Player 2", all_players,
                                      index=min(1,len(all_players)-1), key="fp_p2")

        def gp(name):
            r = player_agg[player_agg["player"]==name]
            if r.empty: return None
            r = r.iloc[0]
            return {"player":name,"team":r["team"],"pos":r["position"],
                    "matches":int(r["matches"]),"goals":int(r["goals"]),
                    "assists":int(r["assists"]),"gc":int(r["goal_contributions"]),
                    "gpm":float(r["goals_per_match"]),"apm":float(r["assists_per_match"]),
                    "shots":int(r["shots"]),"acc":float(r["shot_accuracy"]),
                    "yellow":int(r["yellow_cards"]),"red":int(r["red_cards"])}

        s1=gp(p1); s2=gp(p2)
        if not s1 or not s2: st.warning("No data."); return

        metrics = [
            ("Matches",       s1["matches"], s2["matches"], False),
            ("Goals",         s1["goals"],   s2["goals"],   True),
            ("Assists",       s1["assists"], s2["assists"], True),
            ("Goal + Assists",s1["gc"],      s2["gc"],      True),
            ("Goals/Match",   s1["gpm"],     s2["gpm"],     True),
            ("Assists/Match", s1["apm"],     s2["apm"],     True),
            ("Shots",         s1["shots"],   s2["shots"],   True),
            ("Shot Acc %",    s1["acc"],     s2["acc"],     True),
            ("Yellow Cards",  s1["yellow"],  s2["yellow"],  False),
            ("Red Cards",     s1["red"],     s2["red"],     False),
        ]
        html = f"""<table style="width:100%;border-collapse:collapse;font-size:14px;">
          <tr style="background:#1A1E2E;text-align:center;">
            <th style="padding:10px;color:#00D4FF;">{p1}<br>
              <span style="color:#666;font-size:11px;">{s1['team']}</span></th>
            <th style="padding:10px;color:#aaa;">Stat</th>
            <th style="padding:10px;color:#FF6B35;">{p2}<br>
              <span style="color:#666;font-size:11px;">{s2['team']}</span></th>
          </tr>"""
        for label,v1,v2,higher in metrics:
            c1_ = "#2ECC71" if (higher and v1>v2) or (not higher and v1<v2) else "#E74C3C"
            c2_ = "#2ECC71" if (higher and v2>v1) or (not higher and v2<v1) else "#E74C3C"
            if v1==v2: c1_=c2_="#888"
            html += f"""<tr style="border-bottom:1px solid #2A2E3E;text-align:center;">
              <td style="padding:9px;color:{c1_};font-weight:600;">{v1}</td>
              <td style="padding:9px;color:#ccc;">{label}</td>
              <td style="padding:9px;color:{c2_};font-weight:600;">{v2}</td>
            </tr>"""
        html += "</table>"
        st.markdown(html, unsafe_allow_html=True)
        st.markdown("")

        # Bar comparison
        cats   = ["Goals","Assists","G+A","Shots"]
        vals1  = [s1["goals"],s1["assists"],s1["gc"],s1["shots"]]
        vals2  = [s2["goals"],s2["assists"],s2["gc"],s2["shots"]]
        fig = go.Figure()
        fig.add_trace(go.Bar(name=p1,x=cats,y=vals1,marker_color=SPORT_PALETTE[0]))
        fig.add_trace(go.Bar(name=p2,x=cats,y=vals2,marker_color=SPORT_PALETTE[1]))
        fig.update_layout(barmode="group",height=360,paper_bgcolor="#0E1117",
                          plot_bgcolor="#0E1117",font=dict(color="#E0E0E0"),
                          margin=dict(l=40,r=20,t=40,b=40),
                          title=dict(text="Player Stats Comparison",
                                     font=dict(color="#FFF",size=14)))
        fig.update_xaxes(gridcolor="#2A2E3E"); fig.update_yaxes(gridcolor="#2A2E3E")
        st.plotly_chart(fig, use_container_width=True)
