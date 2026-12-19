"""Badminton – Player Comparison Page."""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from utils.data_loader import load_badminton_player_agg, load_badminton_year_stats
from utils.chart_helpers import grouped_bar, radar_chart, stacked_bar, SPORT_PALETTE


def show():
    st.markdown("# ⚖️ Badminton — Player Comparison")

    player_df = load_badminton_player_agg()
    year_df   = load_badminton_year_stats()

    all_players = sorted(player_df["player"].unique())

    col1, col2 = st.columns(2)
    with col1:
        p1 = st.selectbox("Player 1", all_players, index=0)
    with col2:
        p2 = st.selectbox("Player 2", all_players, index=min(1,len(all_players)-1))

    def get_stats(name):
        rows = player_df[player_df["player"]==name]
        if rows.empty:
            return None
        r = rows.iloc[0]
        return {
            "player":      name,
            "country":     r["country"],
            "category":    r["category"],
            "tournaments": int(r["tournaments_entered"]),
            "years":       int(r["years_active"]),
            "matches":     int(r["total_matches"]),
            "wins":        int(r["match_wins"]),
            "win_pct":     float(r["career_win_pct"]),
            "titles":      int(r["titles"]),
            "medals":      int(r["medals"]),
            "golds":       int(r["golds"]),
            "silvers":     int(r["silvers"]),
            "bronzes":     int(r["bronzes"]),
            "finals":      int(r["finals_reached"]),
            "semis":       int(r["semis_reached"]),
        }

    s1 = get_stats(p1)
    s2 = get_stats(p2)

    if s1 is None or s2 is None:
        st.warning("No data for one or both players.")
        return

    # ── Player cards ──────────────────────────────────────────────────────────
    col_p1, col_p2 = st.columns(2)
    for col, s, color in [(col_p1, s1, "#00D4FF"), (col_p2, s2, "#FF6B35")]:
        with col:
            st.markdown(f"""
            <div style="background:#1A1E2E;border-radius:10px;padding:20px;
                        border-top:4px solid {color};text-align:center;">
              <h3 style="color:{color};margin:0 0 6px 0;">{s['player']}</h3>
              <p style="color:#888;margin:0;font-size:13px;">
                {s['country']} · {s['category']}
              </p>
              <p style="color:#ccc;margin:8px 0 0 0;font-size:12px;">
                Career: {s['years']} years active
              </p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("")

    # ── Comparison table ──────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Head-to-Head Stats</p>',
                unsafe_allow_html=True)

    metrics = [
        ("Tournaments Entered", s1["tournaments"], s2["tournaments"], True),
        ("Total Matches",       s1["matches"],     s2["matches"],     False),
        ("Wins",                s1["wins"],         s2["wins"],        True),
        ("Win %",               s1["win_pct"],      s2["win_pct"],     True),
        ("Titles",              s1["titles"],       s2["titles"],      True),
        ("Total Medals",        s1["medals"],       s2["medals"],      True),
        ("🥇 Golds",            s1["golds"],        s2["golds"],       True),
        ("🥈 Silvers",          s1["silvers"],      s2["silvers"],     True),
        ("🥉 Bronzes",          s1["bronzes"],      s2["bronzes"],     True),
        ("Finals Reached",      s1["finals"],       s2["finals"],      True),
        ("Semis Reached",       s1["semis"],        s2["semis"],       True),
    ]

    header = f"""
    <table style="width:100%;border-collapse:collapse;font-size:14px;">
      <tr style="background:#1A1E2E;text-align:center;">
        <th style="padding:10px;color:#00D4FF;">{p1}</th>
        <th style="padding:10px;color:#aaa;">Stat</th>
        <th style="padding:10px;color:#FF6B35;">{p2}</th>
      </tr>"""
    rows_html = ""
    for label,v1,v2,higher in metrics:
        c1 = "#2ECC71" if (higher and v1>v2) or (not higher and v1<v2) else "#E74C3C"
        c2 = "#2ECC71" if (higher and v2>v1) or (not higher and v2<v1) else "#E74C3C"
        if v1==v2: c1=c2="#888"
        rows_html += f"""
        <tr style="border-bottom:1px solid #2A2E3E;text-align:center;">
          <td style="padding:9px;color:{c1};font-weight:600;">{v1}</td>
          <td style="padding:9px;color:#ccc;">{label}</td>
          <td style="padding:9px;color:{c2};font-weight:600;">{v2}</td>
        </tr>"""
    st.markdown(header+rows_html+"</table>", unsafe_allow_html=True)
    st.markdown("")

    # ── Medal comparison bar ───────────────────────────────────────────────────
    st.markdown('<p class="section-header">Medal Comparison</p>',
                unsafe_allow_html=True)

    fig = go.Figure()
    cats   = ["Gold","Silver","Bronze","Titles","Finals"]
    vals1  = [s1["golds"],s1["silvers"],s1["bronzes"],s1["titles"],s1["finals"]]
    vals2  = [s2["golds"],s2["silvers"],s2["bronzes"],s2["titles"],s2["finals"]]
    fig.add_trace(go.Bar(name=p1, x=cats, y=vals1, marker_color=SPORT_PALETTE[0]))
    fig.add_trace(go.Bar(name=p2, x=cats, y=vals2, marker_color=SPORT_PALETTE[1]))
    fig.update_layout(
        barmode="group", height=360,
        paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
        font=dict(color="#E0E0E0"), margin=dict(l=40,r=20,t=40,b=40),
        title=dict(text="Awards & Results Comparison",
                   font=dict(color="#FFF",size=14)),
    )
    fig.update_xaxes(gridcolor="#2A2E3E")
    fig.update_yaxes(gridcolor="#2A2E3E")
    st.plotly_chart(fig, use_container_width=True)

    # ── Radar chart ────────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Radar — Normalised Comparison</p>',
                unsafe_allow_html=True)

    def norm(v, mx): return round(v/mx*100,1) if mx>0 else 0

    mx_t = max(s1["titles"],   s2["titles"],   1)
    mx_m = max(s1["medals"],   s2["medals"],   1)
    mx_g = max(s1["golds"],    s2["golds"],    1)
    mx_w = max(s1["win_pct"],  s2["win_pct"],  1)
    mx_f = max(s1["finals"],   s2["finals"],   1)

    cats_r = ["Titles","Medals","Golds","Win %","Finals"]
    rv1 = [norm(s1["titles"],mx_t), norm(s1["medals"],mx_m), norm(s1["golds"],mx_g),
           norm(s1["win_pct"],mx_w), norm(s1["finals"],mx_f)]
    rv2 = [norm(s2["titles"],mx_t), norm(s2["medals"],mx_m), norm(s2["golds"],mx_g),
           norm(s2["win_pct"],mx_w), norm(s2["finals"],mx_f)]

    fig = radar_chart(cats_r, [rv1,rv2], [p1,p2],
                      title="Player Radar Comparison")
    st.plotly_chart(fig, use_container_width=True)

    # ── Year-wise title trend ──────────────────────────────────────────────────
    st.markdown('<p class="section-header">Year-wise Titles Comparison</p>',
                unsafe_allow_html=True)

    yp1 = year_df[year_df["player"]==p1][["year","titles"]].rename(columns={"titles":p1})
    yp2 = year_df[year_df["player"]==p2][["year","titles"]].rename(columns={"titles":p2})
    merged = pd.merge(yp1, yp2, on="year", how="outer").fillna(0).sort_values("year")

    if not merged.empty:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=merged["year"], y=merged[p1],
                                  name=p1, mode="lines+markers",
                                  line=dict(color=SPORT_PALETTE[0],width=2)))
        fig2.add_trace(go.Scatter(x=merged["year"], y=merged[p2],
                                  name=p2, mode="lines+markers",
                                  line=dict(color=SPORT_PALETTE[1],width=2)))
        fig2.update_layout(
            height=340, paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
            font=dict(color="#E0E0E0"), margin=dict(l=40,r=20,t=40,b=40),
            title=dict(text="Titles per Year",font=dict(color="#FFF",size=14)),
        )
        fig2.update_xaxes(gridcolor="#2A2E3E")
        fig2.update_yaxes(gridcolor="#2A2E3E")
        st.plotly_chart(fig2, use_container_width=True)
