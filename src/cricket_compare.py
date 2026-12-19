"""Cricket – Player / Team Comparison Page."""

import math
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

def _si(val, default=0):
    """Safe int — returns default for NaN/None instead of crashing."""
    try:
        return default if (val is None or (isinstance(val, float) and math.isnan(val))) else int(val)
    except (ValueError, TypeError):
        return default
from utils.data_loader import load_player_agg, load_team_stats, load_cricket_matches
from utils.chart_helpers import grouped_bar, radar_chart, bar_chart, SPORT_PALETTE


def show():
    st.markdown("# ⚖️ Cricket — Compare")

    mode = st.radio("Compare", ["Players", "Teams"], horizontal=True)

    if mode == "Players":
        _compare_players()
    else:
        _compare_teams()


def _compare_players():
    player_agg = load_player_agg()
    all_players = sorted(player_agg["player"].unique())

    col1, col2, col3 = st.columns([1.2, 1.2, 0.6])
    with col1:
        p1 = st.selectbox("Player 1", all_players, index=0)
    with col2:
        p2 = st.selectbox("Player 2", all_players,
                          index=min(1, len(all_players)-1))
    with col3:
        fmt = st.selectbox("Format", ["ALL","T20","ODI","T20I"])

    def get_stats(name, fmt):
        if fmt == "ALL":
            rows = player_agg[player_agg["player"] == name]
            if rows.empty:
                return None
            innings = _si(rows["innings"].sum())
            balls   = _si(rows["total_balls"].sum())
            runs    = _si(rows["total_runs"].sum())
            wkts    = _si(rows["total_wickets"].sum())
            bowl_r  = _si(rows["total_bowl_runs"].sum())
            overs   = float(rows["total_overs"].sum())
            return {
                "player":  name,
                "role":    rows["role"].iloc[0],
                "matches": _si(rows["matches"].sum()),
                "innings": innings,
                "runs":    runs,
                "bat_avg": round(runs/innings,2) if innings > 0 else 0,
                "bat_sr":  round(runs/balls*100,2) if balls > 0 else 0,
                "fifties": _si(rows["fifties"].sum()),
                "hundreds":_si(rows["hundreds"].sum()),
                "high_sc": _si(rows["highest_score"].max()),
                "wickets": wkts,
                "bowl_avg":round(bowl_r/wkts,2) if wkts > 0 else 0,
                "economy": round(bowl_r/overs,2) if overs > 0 else 0,
            }
        else:
            rows = player_agg[(player_agg["player"] == name) &
                              (player_agg["format"] == fmt)]
            if rows.empty:
                return None
            r = rows.iloc[0]
            return {
                "player":  name,
                "role":    r["role"],
                "matches": _si(r["matches"]),
                "innings": _si(r["innings"]),
                "runs":    _si(r["total_runs"]),
                "bat_avg": float(r["bat_avg"]) if pd.notna(r["bat_avg"]) else 0.0,
                "bat_sr":  float(r["bat_sr"])  if pd.notna(r["bat_sr"])  else 0.0,
                "fifties": _si(r["fifties"]),
                "hundreds":_si(r["hundreds"]),
                "high_sc": _si(r["highest_score"]),
                "wickets": _si(r["total_wickets"]),
                "bowl_avg":float(r["bowl_avg"])     if pd.notna(r["bowl_avg"])     else 0.0,
                "economy": float(r["bowl_economy"]) if pd.notna(r["bowl_economy"]) else 0.0,
            }

    s1 = get_stats(p1, fmt)
    s2 = get_stats(p2, fmt)

    if s1 is None or s2 is None:
        st.warning("Insufficient data for one or both players in this format.")
        return

    # ── Side-by-side KPI table ────────────────────────────────────────────────
    st.markdown('<p class="section-header">Head-to-Head Stats</p>',
                unsafe_allow_html=True)

    metrics = [
        ("Matches",       s1["matches"],  s2["matches"],  False),
        ("Innings",       s1["innings"],  s2["innings"],  False),
        ("Runs",          s1["runs"],     s2["runs"],     True),
        ("Batting Avg",   s1["bat_avg"],  s2["bat_avg"],  True),
        ("Strike Rate",   s1["bat_sr"],   s2["bat_sr"],   True),
        ("50s",           s1["fifties"],  s2["fifties"],  True),
        ("100s",          s1["hundreds"], s2["hundreds"], True),
        ("Highest Score", s1["high_sc"],  s2["high_sc"],  True),
        ("Wickets",       s1["wickets"],  s2["wickets"],  True),
        ("Bowling Avg",   s1["bowl_avg"], s2["bowl_avg"],  False),  # lower=better
        ("Economy",       s1["economy"],  s2["economy"],   False),
    ]

    header = f"""
    <table style="width:100%;border-collapse:collapse;font-size:14px;">
      <tr style="background:#1A1E2E;color:#888;text-align:center;">
        <th style="padding:10px;color:#00D4FF;">{p1}</th>
        <th style="padding:10px;color:#aaa;">Stat</th>
        <th style="padding:10px;color:#FF6B35;">{p2}</th>
      </tr>
    """
    rows_html = ""
    for label, v1, v2, higher_better in metrics:
        if higher_better:
            c1 = "#2ECC71" if v1 > v2 else ("#888" if v1 == v2 else "#E74C3C")
            c2 = "#2ECC71" if v2 > v1 else ("#888" if v1 == v2 else "#E74C3C")
        else:
            # For bowling avg / economy — lower is better
            c1 = "#2ECC71" if (v1 < v2 and v1 > 0) else ("#888" if v1 == v2 else "#E74C3C")
            c2 = "#2ECC71" if (v2 < v1 and v2 > 0) else ("#888" if v1 == v2 else "#E74C3C")

        rows_html += f"""
        <tr style="border-bottom:1px solid #2A2E3E;text-align:center;">
          <td style="padding:9px;color:{c1};font-weight:600;">{v1}</td>
          <td style="padding:9px;color:#ccc;">{label}</td>
          <td style="padding:9px;color:{c2};font-weight:600;">{v2}</td>
        </tr>"""

    st.markdown(header + rows_html + "</table>", unsafe_allow_html=True)
    st.markdown("")

    # ── Bar comparison ────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Visual Comparison</p>',
                unsafe_allow_html=True)

    bat_cats  = ["Runs","Batting Avg","Strike Rate","50s","100s"]
    bat_vals1 = [s1["runs"], s1["bat_avg"], s1["bat_sr"], s1["fifties"], s1["hundreds"]]
    bat_vals2 = [s2["runs"], s2["bat_avg"], s2["bat_sr"], s2["fifties"], s2["hundreds"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(name=p1, x=bat_cats, y=bat_vals1,
                         marker_color=SPORT_PALETTE[0]))
    fig.add_trace(go.Bar(name=p2, x=bat_cats, y=bat_vals2,
                         marker_color=SPORT_PALETTE[1]))
    fig.update_layout(
        barmode="group", height=360,
        paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
        font=dict(color="#E0E0E0"),
        margin=dict(l=40,r=20,t=40,b=40),
        title=dict(text="Batting Comparison", font=dict(color="#FFF",size=14)),
    )
    fig.update_xaxes(gridcolor="#2A2E3E")
    fig.update_yaxes(gridcolor="#2A2E3E")
    st.plotly_chart(fig, use_container_width=True)

    # ── Radar chart ───────────────────────────────────────────────────────────
    def normalise(v, max_v):
        return round(v / max_v * 100, 1) if max_v > 0 else 0

    max_runs  = max(s1["runs"], s2["runs"], 1)
    max_avg   = max(s1["bat_avg"], s2["bat_avg"], 1)
    max_sr    = max(s1["bat_sr"], s2["bat_sr"], 1)
    max_50s   = max(s1["fifties"], s2["fifties"], 1)
    max_wkts  = max(s1["wickets"], s2["wickets"], 1)

    radar_cats = ["Runs", "Bat Avg", "Strike Rate", "50s", "Wickets"]
    rv1 = [normalise(s1["runs"],max_runs), normalise(s1["bat_avg"],max_avg),
           normalise(s1["bat_sr"],max_sr), normalise(s1["fifties"],max_50s),
           normalise(s1["wickets"],max_wkts)]
    rv2 = [normalise(s2["runs"],max_runs), normalise(s2["bat_avg"],max_avg),
           normalise(s2["bat_sr"],max_sr), normalise(s2["fifties"],max_50s),
           normalise(s2["wickets"],max_wkts)]

    fig = radar_chart(radar_cats, [rv1, rv2], [p1, p2],
                      title="Normalised Radar Comparison")
    st.plotly_chart(fig, use_container_width=True)


def _compare_teams():
    team_stats = load_team_stats()
    matches    = load_cricket_matches()

    all_teams = sorted(team_stats["team"].unique())
    col1, col2, col3 = st.columns([1.2, 1.2, 0.6])
    with col1:
        t1 = st.selectbox("Team 1", all_teams, index=0)
    with col2:
        t2 = st.selectbox("Team 2", all_teams, index=min(1,len(all_teams)-1))
    with col3:
        fmt = st.selectbox("Format", ["ALL","T20","ODI","T20I"])

    def get_team(name, fmt):
        if fmt == "ALL":
            rows = team_stats[team_stats["team"] == name]
        else:
            rows = team_stats[(team_stats["team"] == name) &
                              (team_stats["format"] == fmt)]
        if rows.empty:
            return None
        r = rows.sum(numeric_only=True)
        total  = int(r["matches"])
        wins   = int(r["wins"])
        losses = int(r["losses"])
        # avg_score and highest_score filled with 0 by ensure_team_stats_cols
        avg_sc  = round(float(rows["avg_score"].mean()), 1) \
                  if "avg_score" in rows.columns else 0.0
        high_sc = _si(rows["highest_score"].max()) \
                  if "highest_score" in rows.columns else 0
        return {
            "team":       name,
            "matches":    total,
            "wins":       wins,
            "losses":     losses,
            "win_pct":    round(wins/total*100, 2) if total > 0 else 0,
            "avg_score":  avg_sc,
            "high_score": high_sc,
        }

    s1 = get_team(t1, fmt)
    s2 = get_team(t2, fmt)

    if s1 is None or s2 is None:
        st.warning("No data for one or both teams.")
        return

    # ── Stats table ───────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Team Comparison</p>',
                unsafe_allow_html=True)

    tm = [
        ("Matches",      s1["matches"],   s2["matches"],   False),
        ("Wins",         s1["wins"],      s2["wins"],      True),
        ("Losses",       s1["losses"],    s2["losses"],    False),
        ("Win %",        s1["win_pct"],   s2["win_pct"],   True),
        ("Avg Score",    s1["avg_score"], s2["avg_score"], True),
        ("Highest Score",s1["high_score"],s2["high_score"],True),
    ]
    header = f"""
    <table style="width:100%;border-collapse:collapse;font-size:14px;">
      <tr style="background:#1A1E2E;text-align:center;">
        <th style="padding:10px;color:#00D4FF;">{t1}</th>
        <th style="padding:10px;color:#aaa;">Stat</th>
        <th style="padding:10px;color:#FF6B35;">{t2}</th>
      </tr>"""
    rows_html=""
    for label,v1,v2,higher in tm:
        c1 = "#2ECC71" if (higher and v1>v2) or (not higher and v1<v2) else "#E74C3C"
        c2 = "#2ECC71" if (higher and v2>v1) or (not higher and v2<v1) else "#E74C3C"
        if v1 == v2: c1 = c2 = "#888"
        rows_html += f"""
        <tr style="border-bottom:1px solid #2A2E3E;text-align:center;">
          <td style="padding:9px;color:{c1};font-weight:600;">{v1}</td>
          <td style="padding:9px;color:#ccc;">{label}</td>
          <td style="padding:9px;color:{c2};font-weight:600;">{v2}</td>
        </tr>"""
    st.markdown(header+rows_html+"</table>", unsafe_allow_html=True)
    st.markdown("")

    # ── H2H between these teams ────────────────────────────────────────────────
    h2h = matches[
        ((matches["team1"]==t1)&(matches["team2"]==t2)) |
        ((matches["team1"]==t2)&(matches["team2"]==t1))
    ].copy()
    if fmt != "ALL":
        h2h = h2h[h2h["format"]==fmt]

    if not h2h.empty:
        st.markdown(f'<p class="section-header">Head-to-Head: {t1} vs {t2}</p>',
                    unsafe_allow_html=True)
        h1_wins = len(h2h[h2h["winner"]==t1])
        h2_wins = len(h2h[h2h["winner"]==t2])
        col_x, col_y = st.columns(2)
        with col_x:
            from utils.chart_helpers import donut_chart
            fig = donut_chart([t1, t2], [h1_wins, h2_wins],
                              title=f"H2H Results ({len(h2h)} matches)")
            st.plotly_chart(fig, use_container_width=True)
        with col_y:
            yr_h2h = h2h.groupby(["year","winner"]).size().reset_index(name="wins")
            import plotly.express as px
            fig2 = px.bar(yr_h2h, x="year", y="wins", color="winner",
                          barmode="group",
                          color_discrete_map={t1: SPORT_PALETTE[0],
                                              t2: SPORT_PALETTE[1]})
            fig2.update_layout(
                height=350, paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
                font=dict(color="#E0E0E0"), margin=dict(l=40,r=20,t=40,b=40),
                title=dict(text="H2H Year-wise Wins",font=dict(color="#FFF",size=14)),
            )
            fig2.update_xaxes(gridcolor="#2A2E3E")
            fig2.update_yaxes(gridcolor="#2A2E3E")
            st.plotly_chart(fig2, use_container_width=True)
