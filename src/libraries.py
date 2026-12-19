"""
Libraries & Visualization Concepts Page
=========================================
Demonstrates all six required concepts explicitly:
  1. NumPy           — array operations, statistics, broadcasting
  2. Pandas          — DataFrame ops, wrangling, aggregation
  3. Data Wrangling  — filter, groupby, merge, pivot, feature engineering
  4. Matplotlib      — static charts directly from data
  5. Seaborn         — statistical visualizations
  6. Data Visualization — comparison of all chart types

Each section shows live code + output from the actual datasets.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from utils.data_loader import (
    load_cricket_matches, load_player_agg, load_team_stats,
    load_team_year_stats, load_badminton_player_agg,
    load_football_matches, load_football_player_agg,
    load_tennis_player_agg,
)

DARK   = "#0E1117"
CARD   = "#1A1E2E"
ACCENT = "#00D4FF"
ACCENT2= "#FF6B35"
WHITE  = "#E0E0E0"
GRID   = "#2A2E3E"


# ── Helpers ────────────────────────────────────────────────────────────────────
def _mpl_style():
    plt.rcParams.update({
        "figure.facecolor": DARK,  "axes.facecolor":  CARD,
        "axes.edgecolor":   GRID,  "axes.labelcolor": WHITE,
        "xtick.color":      WHITE, "ytick.color":     WHITE,
        "text.color":       WHITE, "grid.color":      GRID,
        "grid.linestyle":   "--",  "grid.alpha":      0.4,
        "axes.titlecolor":  WHITE, "axes.titlesize":  13,
        "axes.labelsize":   11,    "xtick.labelsize": 9,
        "ytick.labelsize":  9,     "legend.facecolor":CARD,
        "legend.edgecolor": GRID,  "legend.fontsize": 9,
        "font.family":      "DejaVu Sans",
    })

def _show(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

def _code(s):
    st.code(s.strip(), language="python")

def _has(df, col):
    """True if column exists and has at least one non-NaN value."""
    return col in df.columns and df[col].notna().any()

def _best_score_col(matches):
    """Return the best available numeric score column."""
    for c in ["team1_score", "win_by_runs", "win_by_wickets"]:
        if _has(matches, c):
            return c
    return None

def _safe_vals(matches, col):
    if _has(matches, col):
        return matches[col].dropna().values
    return np.array([0])


# ══════════════════════════════════════════════════════════════════════════════
def show():
    st.markdown("# 📚 Libraries & Visualization Concepts")
    st.markdown("""
    <div class="info-box">
      This page demonstrates all six core concepts used in this DAV project —
      <strong>NumPy, Pandas, Data Wrangling, Matplotlib, Seaborn</strong>, and
      <strong>Data Visualization</strong> — using the actual sports datasets.
    </div>
    """, unsafe_allow_html=True)

    t1, t2, t3, t4, t5, t6 = st.tabs([
        "🔢 NumPy", "🐼 Pandas", "🔧 Data Wrangling",
        "📈 Matplotlib", "🎨 Seaborn", "📊 Visualization",
    ])
    with t1: _numpy_tab()
    with t2: _pandas_tab()
    with t3: _wrangling_tab()
    with t4: _matplotlib_tab()
    with t5: _seaborn_tab()
    with t6: _visualization_tab()


# ══════════════════════════════════════════════════════════════════════════════
#  1. NUMPY
# ══════════════════════════════════════════════════════════════════════════════
def _numpy_tab():
    st.markdown("## 🔢 NumPy — Numerical Computing")
    matches    = load_cricket_matches()
    player_agg = load_player_agg()
    score_col  = _best_score_col(matches)
    scores     = _safe_vals(matches, score_col) if score_col else np.array([0])

    # A. Array statistics
    st.markdown("### A · Array Statistics on Match Data")
    _code("""
import numpy as np
scores = matches["win_by_runs"].values
print("Mean  :", np.mean(scores).round(2))
print("Median:", np.median(scores).round(2))
print("Std   :", np.std(scores).round(2))
print("Pctile 25/75:", np.percentile(scores, [25, 75]))
    """)
    cols = st.columns(6)
    for col, (lbl, val) in zip(cols, [
        ("Mean",    round(float(np.mean(scores)), 2)),
        ("Median",  round(float(np.median(scores)), 2)),
        ("Std Dev", round(float(np.std(scores)), 2)),
        ("Min",     int(np.min(scores))),
        ("Max",     int(np.max(scores))),
        ("IQR",     round(float(np.percentile(scores,75)-np.percentile(scores,25)), 2)),
    ]):
        col.metric(lbl, val)

    # B. np.where
    st.markdown("### B · `np.where()` — Conditional Column Derivation")
    _code("""
player_agg["bat_sr"] = np.where(
    player_agg["total_balls"] > 0,
    (player_agg["total_runs"] / player_agg["total_balls"] * 100).round(2),
    0.0
)
player_agg["perf_tier"] = np.where(
    player_agg["bat_avg"] >= 40, "Elite",
    np.where(player_agg["bat_avg"] >= 25, "Good", "Developing")
)
    """)
    demo = player_agg[["player","total_runs","total_balls","bat_avg"]].copy()
    demo["bat_sr_np"] = np.where(
        demo["total_balls"] > 0,
        (demo["total_runs"] / demo["total_balls"] * 100).round(2), 0.0
    )
    demo["perf_tier"] = np.where(
        demo["bat_avg"] >= 40, "Elite",
        np.where(demo["bat_avg"] >= 25, "Good", "Developing")
    )
    st.dataframe(demo.head(10), use_container_width=True)

    # C. Broadcasting
    st.markdown("### C · Broadcasting — Normalising to 0–100 Scale")
    _code("""
arr = matches["win_by_runs"].values
normalised = (arr - arr.min()) / (arr.max() - arr.min()) * 100
    """)
    if score_col:
        demo2 = matches[["team1", score_col]].copy()
        arr   = _safe_vals(matches, score_col)
        rng   = arr.max() - arr.min()
        demo2["normalised_0_100"] = np.where(
            rng > 0,
            ((demo2[score_col] - arr.min()) / rng * 100).round(2),
            0.0
        )
        st.dataframe(demo2.head(8), use_container_width=True)

    # D. Outlier detection
    st.markdown("### D · Outlier Detection with `np.percentile()`")
    _code("""
q1, q3   = np.percentile(scores, 25), np.percentile(scores, 75)
iqr      = q3 - q1
lower    = q1 - 1.5 * iqr
upper    = q3 + 1.5 * iqr
outliers = scores[(scores < lower) | (scores > upper)]
    """)
    q1, q3   = np.percentile(scores, 25), np.percentile(scores, 75)
    iqr      = q3 - q1
    lower, upper = q1 - 1.5*iqr, q3 + 1.5*iqr
    outliers = scores[(scores < lower) | (scores > upper)]
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Q1",       round(float(q1), 1))
    c2.metric("Q3",       round(float(q3), 1))
    c3.metric("IQR",      round(float(iqr), 1))
    c4.metric("Outliers", len(outliers))

    # E. Rolling win rate
    st.markdown("### E · Cumulative Win Rate (Rolling — No Data Leakage)")
    _code("""
# ML feature: team's win% from all PRIOR matches only (no leakage)
team_wins, team_played, hist_win_pct = {}, {}, []
for _, row in matches.sort_values("date").iterrows():
    t1 = row["team1"]
    p  = team_played.get(t1, 0)
    w  = team_wins.get(t1, 0)
    hist_win_pct.append(w / p if p > 0 else 0.5)
    team_played[t1] = p + 1
    if row["winner"] == t1:
        team_wins[t1] = w + 1
    """)
    st.markdown("""
    <div class="info-box">
      Implemented in <code>utils/ml_pipeline.py</code>. The model only sees
      information available <strong>before</strong> the match — no data leakage.
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  2. PANDAS
# ══════════════════════════════════════════════════════════════════════════════
def _pandas_tab():
    st.markdown("## 🐼 Pandas — Data Manipulation")
    matches    = load_cricket_matches()
    player_agg = load_player_agg()
    team_stats = load_team_stats()
    has_score  = _has(matches, "team1_score")

    # A. Structure
    st.markdown("### A · DataFrame Structure — Cricket Matches")
    _code("""
df = pd.read_csv("data/processed/cricket_matches.csv", parse_dates=["date"])
print(df.shape)
print(df.dtypes)
print(df.isnull().sum())
    """)
    c1,c2,c3 = st.columns(3)
    c1.metric("Rows",       f"{len(matches):,}")
    c2.metric("Columns",    matches.shape[1])
    c3.metric("Null cells", int(matches.isnull().sum().sum()))
    with st.expander("Column dtypes"):
        st.dataframe(matches.dtypes.reset_index().rename(
            columns={"index":"Column",0:"dtype"}), use_container_width=True)

    # B. describe
    st.markdown("### B · `df.describe()` — Descriptive Statistics")
    _code("matches[[available_numeric_cols]].describe().round(2)")
    num_cols = [c for c in ["win_by_runs","win_by_wickets","batting_first_won",
                             "toss_match_win","team1_score","team2_score","run_diff"]
                if _has(matches, c)]
    if num_cols:
        st.dataframe(matches[num_cols].describe().round(2), use_container_width=True)

    # C. value_counts
    st.markdown("### C · `value_counts()` — Format Distribution")
    _code("matches['format'].value_counts()")
    col_a, col_b = st.columns(2)
    with col_a:
        st.dataframe(matches["format"].value_counts().rename_axis("Format")
                     .reset_index(name="Count"), use_container_width=True)
    with col_b:
        if _has(matches, "result"):
            st.dataframe(matches["result"].value_counts().rename_axis("Result")
                         .reset_index(name="Count"), use_container_width=True)

    # D. loc filter
    st.markdown("### D · `df.loc[]` Boolean Filtering")
    _code("""
# T20 matches won by toss winner batting first
filtered = matches.loc[
    (matches["format"] == "T20") &
    (matches["toss_decision"] == "bat") &
    (matches["toss_match_win"] == 1)
]
    """)
    demo = matches.loc[
        (matches["format"]=="T20") &
        (matches["toss_decision"]=="bat") &
        (matches["toss_match_win"]==1),
        ["date","team1","team2","toss_winner","winner","venue"]
    ].head(8).copy()
    demo["date"] = demo["date"].astype(str).str[:10]
    st.dataframe(demo.reset_index(drop=True), use_container_width=True)

    # E. groupby agg
    st.markdown("### E · `groupby().agg()` — Team Performance Aggregation")
    _code("""
team_perf = matches.groupby("team1").agg(
    matches_played = ("match_id",  "count"),
    wins           = ("winner",    lambda x: (x == x.name).sum()),
    toss_wins      = ("toss_winner",lambda x:(x==x.name).sum()),
).reset_index()
    """)
    team_perf = matches.groupby("team1").agg(
        matches_played=("match_id",   "count"),
        toss_wins=("toss_winner",     lambda x: (x == x.name).sum()),
        bat_first=("batting_first_team", lambda x: (x == x.name).sum()),
    ).reset_index()
    st.dataframe(team_perf.head(10), use_container_width=True)

    # F. merge
    st.markdown("### F · `pd.merge()` — Joining DataFrames")
    _code("""
merged = pd.merge(
    player_agg[["player","team","total_runs","bat_avg"]],
    team_stats[team_stats["format"]=="ALL"][["team","win_pct"]],
    on="team", how="left"
)
    """)
    ts_all = team_stats[team_stats["format"]=="ALL"][["team","win_pct"]]
    if not ts_all.empty:
        merged = pd.merge(
            player_agg[["player","team","total_runs","bat_avg"]],
            ts_all, on="team", how="left"
        )
        st.dataframe(merged.head(10), use_container_width=True)

    # G. pivot_table
    st.markdown("### G · `pd.pivot_table()` — Year × Format Batting-First Win Rate")
    _code("""
pivot = pd.pivot_table(
    matches, values="batting_first_won",
    index="year", columns="format", aggfunc="mean"
).round(3)
    """)
    pivot = pd.pivot_table(
        matches, values="batting_first_won",
        index="year", columns="format", aggfunc="mean"
    ).round(3)
    st.dataframe(pivot, use_container_width=True)
    st.markdown("""
    <div class="info-box">
      Each cell = fraction of matches where the batting-first team won,
      broken down by year and format.
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  3. DATA WRANGLING
# ══════════════════════════════════════════════════════════════════════════════
def _wrangling_tab():
    st.markdown("## 🔧 Data Wrangling")
    matches    = load_cricket_matches()
    player_agg = load_player_agg()
    team_stats = load_team_stats()
    fb_matches = load_football_matches()
    has_score  = _has(matches, "team1_score")

    ops = [
        ("1️⃣ Filtering",    "Selecting rows by condition"),
        ("2️⃣ Sorting",      "Ordering rows"),
        ("3️⃣ Groupby",      "Aggregating by group"),
        ("4️⃣ Merge / Join", "Combining DataFrames"),
        ("5️⃣ Pivot Table",  "Reshaping data"),
        ("6️⃣ Feature Eng.", "Creating new columns"),
        ("7️⃣ String Ops",   "Cleaning text data"),
        ("8️⃣ Missing Values","Handling NaN"),
    ]
    chosen = st.selectbox("Select Operation", [f"{e} — {d}" for e,d in ops])
    idx = [e for e,_ in ops].index(chosen.split(" — ")[0])

    if idx == 0:  # Filtering
        st.markdown("### Filtering — `df[condition]`")
        _code("""
# T20 matches won by batting first
bat_first_wins = matches[
    (matches["format"] == "T20") &
    (matches["batting_first_won"] == 1)
][["date","team1","team2","winner","venue"]]
        """)
        res = matches[
            (matches["format"]=="T20") &
            (matches["batting_first_won"]==1)
        ][["date","team1","team2","winner","venue"]].head(10).copy()
        res["date"] = res["date"].astype(str).str[:10]
        st.dataframe(res.reset_index(drop=True), use_container_width=True)

    elif idx == 1:  # Sorting
        st.markdown("### Sorting — `df.sort_values()`")
        _code("""
# Matches sorted by win margin (runs)
top_margins = (
    matches[matches["result"] == "runs"]
    .sort_values("win_by_runs", ascending=False)
    [["date","team1","team2","winner","win_by_runs"]]
    .head(10)
)
        """)
        res = (matches[matches["result"]=="runs"]
               .sort_values("win_by_runs", ascending=False)
               [["date","team1","team2","winner","win_by_runs"]]
               .head(10)).copy()
        res["date"] = res["date"].astype(str).str[:10]
        st.dataframe(res.reset_index(drop=True), use_container_width=True)

    elif idx == 2:  # Groupby
        st.markdown("### Groupby + Aggregate")
        _code("""
format_trend = (
    matches.groupby(["format","year"])
    .agg(matches=("match_id","count"),
         bat_first_win_rate=("batting_first_won","mean"))
    .round(3).reset_index()
)
        """)
        res = (matches.groupby(["format","year"])
               .agg(matches=("match_id","count"),
                    bat_first_win_rate=("batting_first_won","mean"))
               .round(3).reset_index())
        st.dataframe(res.head(15), use_container_width=True)

    elif idx == 3:  # Merge
        st.markdown("### Merge / Join")
        _code("""
enriched = pd.merge(
    player_agg[["player","team","bat_avg","total_wickets"]],
    team_stats[team_stats["format"]=="ALL"][["team","win_pct"]],
    on="team", how="left"
)
        """)
        ts_all = team_stats[team_stats["format"]=="ALL"][["team","win_pct"]]
        if not ts_all.empty:
            enriched = pd.merge(
                player_agg[["player","team","bat_avg","total_wickets"]],
                ts_all, on="team", how="left"
            )
            st.dataframe(enriched.head(10), use_container_width=True)

    elif idx == 4:  # Pivot
        st.markdown("### Pivot Table")
        _code("""
pivot = pd.pivot_table(
    matches, values="batting_first_won",
    index="city", columns="format", aggfunc="mean"
).round(2)
        """)
        pivot = pd.pivot_table(
            matches, values="batting_first_won",
            index="city", columns="format", aggfunc="mean"
        ).round(2).fillna("-")
        st.dataframe(pivot, use_container_width=True)

    elif idx == 5:  # Feature Engineering
        st.markdown("### Feature Engineering — New Derived Columns")
        _code("""
# These were engineered in utils/real_data_pipeline.py:
matches["toss_match_win"]    = (matches["toss_winner"] == matches["winner"]).astype(int)
matches["batting_first_won"] = (matches["batting_first_team"] == matches["winner"]).astype(int)
player_stats["bat_sr"]       = player_stats["bat_runs"] / player_stats["bat_balls"] * 100
player_stats["is_fifty"]     = (player_stats["bat_runs"] >= 50).astype(int)
player_stats["bowl_economy"] = player_stats["bowl_runs"] / player_stats["bowl_overs"]
        """)
        fe = pd.DataFrame({
            "Feature":       ["toss_match_win","batting_first_won","bat_sr",
                              "is_fifty","is_hundred","is_duck","bowl_economy",
                              "is_four_wicket","is_five_wicket"],
            "Formula":       ["toss_winner == winner","batting_first_team == winner",
                              "bat_runs/bat_balls × 100","bat_runs >= 50",
                              "bat_runs >= 100","runs==0 & dismissed",
                              "bowl_runs / bowl_overs","wickets >= 4","wickets >= 5"],
            "Type":          ["Boolean","Boolean","Rate","Threshold",
                              "Threshold","Boolean","Rate","Threshold","Threshold"],
        })
        st.dataframe(fe, use_container_width=True)

    elif idx == 6:  # String ops
        st.markdown("### String Operations")
        _code("""
matches["city"] = matches["venue"].str.split(",").str[-1].str.strip()
matches["team1"] = matches["team1"].str.strip().str.title()
ipl = matches[matches["tournament"].str.contains("IPL", na=False)]
        """)
        demo = matches[["venue","city","team1","tournament"]].head(8).copy()
        demo["city_extracted"] = demo["venue"].str.split(",").str[-1].str.strip()
        st.dataframe(demo, use_container_width=True)

    elif idx == 7:  # Missing values
        st.markdown("### Missing Value Handling")
        _code("""
df.dropna(subset=["team1","team2","winner"], inplace=True)
df["city"].fillna("Unknown", inplace=True)
df["player_of_match"].fillna("Not Recorded", inplace=True)
df["home_goals"] = df["home_goals"].clip(0, 15)
        """)
        null_counts = matches.isnull().sum().reset_index()
        null_counts.columns = ["Column","Null Count"]
        null_counts = null_counts[null_counts["Null Count"] > 0]
        if null_counts.empty:
            st.success("✅ Cricket matches dataset: zero null values after preprocessing.")
        else:
            st.dataframe(null_counts, use_container_width=True)
        for fn, desc in [
            ("dropna()",         "Dropped rows missing team1/team2/winner"),
            ("fillna()",         "Filled city='Unknown', player_of_match='Not Recorded'"),
            ("clip()",           "Clipped goals [0,15], batsman_runs [0,6]"),
            ("astype()",         "Cast season→int, date→datetime64, bool→int"),
            ("drop_duplicates()","Removed duplicate match_id rows"),
        ]:
            st.markdown(f"""
            <div style="display:flex;gap:12px;padding:6px 0;border-bottom:1px solid #1E2235;">
              <code style="background:#00D4FF22;color:#00D4FF;padding:2px 8px;
                           border-radius:4px;min-width:150px;">{fn}</code>
              <span style="color:#ccc;font-size:13px;">{desc}</span>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  4. MATPLOTLIB
# ══════════════════════════════════════════════════════════════════════════════
def _matplotlib_tab():
    st.markdown("## 📈 Matplotlib — Static Chart Library")
    st.markdown("""<div class="info-box">
      Matplotlib provides fine-grained control over chart elements.
      All charts below are generated directly from the sports datasets.
    </div>""", unsafe_allow_html=True)

    _mpl_style()
    matches    = load_cricket_matches()
    player_agg = load_player_agg()
    team_stats = load_team_stats()
    fb_matches = load_football_matches()
    has_score  = _has(matches, "team1_score")

    # 1. Line chart — matches per season or avg score
    st.markdown("### 1 · Line Chart — IPL Performance Trend per Season")
    ipl = matches[matches["format"]=="T20"].copy()
    if has_score:
        _code("""
yr = ipl.groupby("year")["team1_score"].mean().reset_index()
ax.plot(yr["year"], yr["team1_score"], marker="o", color="#00D4FF")
        """)
        yr = ipl.groupby("year")["team1_score"].mean().reset_index()
        y_col, y_label = "team1_score", "Avg Score"
    else:
        _code("""
yr = ipl.groupby("year").size().reset_index(name="matches")
ax.plot(yr["year"], yr["matches"], marker="o", color="#00D4FF")
        """)
        yr = ipl.groupby("year").size().reset_index(name="matches")
        y_col, y_label = "matches", "Matches Played"

    fig, ax = plt.subplots(figsize=(10, 4), facecolor=DARK)
    ax.set_facecolor(CARD)
    ax.plot(yr["year"], yr[y_col], marker="o", color=ACCENT, linewidth=2.5, markersize=6)
    ax.fill_between(yr["year"], yr[y_col], alpha=0.15, color=ACCENT)
    ax.set_title(f"IPL — {y_label} per Season", color=WHITE, pad=12)
    ax.set_xlabel("Season", color=WHITE); ax.set_ylabel(y_label, color=WHITE)
    ax.tick_params(colors=WHITE); ax.grid(True, color=GRID, linestyle="--", alpha=0.4)
    for spine in ax.spines.values(): spine.set_edgecolor(GRID)
    plt.tight_layout(); _show(fig)

    # 2. Horizontal bar — top run scorers
    st.markdown("### 2 · Horizontal Bar Chart — Top 10 Run Scorers")
    _code("""
top10 = player_agg.groupby("player")["total_runs"].sum().nlargest(10)
ax.barh(top10.index, top10.values, color="#FF6B35")
    """)
    top10 = (player_agg.groupby("player")["total_runs"].sum()
             .nlargest(10).reset_index().sort_values("total_runs"))
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=DARK)
    ax.set_facecolor(CARD)
    bars = ax.barh(top10["player"], top10["total_runs"], color=ACCENT2, edgecolor="none", height=0.65)
    ax.bar_label(bars, fmt="%d", padding=4, color=WHITE, fontsize=9)
    ax.set_title("Top 10 Run Scorers (All Formats)", color=WHITE, pad=12)
    ax.set_xlabel("Total Runs", color=WHITE)
    ax.tick_params(colors=WHITE); ax.grid(axis="x", color=GRID, linestyle="--", alpha=0.4)
    for spine in ax.spines.values(): spine.set_edgecolor(GRID)
    plt.tight_layout(); _show(fig)

    # 3. Histogram — win margin or score distribution
    st.markdown("### 3 · Histogram — Match Score / Margin Distribution")
    fmts_avail = [f for f in ["T20","ODI","T20I"] if f in matches["format"].unique()]
    plot_col   = "team1_score" if has_score else "win_by_runs"
    _code(f"""
for fmt in {fmts_avail}:
    data = matches[matches["format"]==fmt]["{plot_col}"]
    ax.hist(data, bins=25, alpha=0.85)
    """)
    fig, axes = plt.subplots(1, len(fmts_avail),
                              figsize=(5*len(fmts_avail), 4), facecolor=DARK)
    if len(fmts_avail) == 1: axes = [axes]
    colors = [ACCENT, ACCENT2, "#2ECC71"]
    for ax, fmt, clr in zip(axes, fmts_avail, colors):
        ax.set_facecolor(CARD)
        data = matches[matches["format"]==fmt][plot_col].dropna()
        ax.hist(data, bins=25, color=clr, edgecolor="none", alpha=0.85)
        ax.set_title(f"{fmt} — {plot_col.replace('_',' ').title()}", color=WHITE, pad=8)
        ax.set_xlabel(plot_col.replace('_',' ').title(), color=WHITE)
        ax.set_ylabel("Matches", color=WHITE)
        ax.tick_params(colors=WHITE)
        ax.grid(axis="y", color=GRID, linestyle="--", alpha=0.4)
        for spine in ax.spines.values(): spine.set_edgecolor(GRID)
    plt.tight_layout(); _show(fig)

    # 4. Grouped bar — football results
    st.markdown("### 4 · Grouped Bar Chart — Football Results per Competition")
    _code("""
comp_res = fb_matches.groupby("competition")["result"].value_counts().unstack(fill_value=0)
x = np.arange(len(comp_res)); w = 0.25
ax.bar(x-w, comp_res["Home Win"], w, label="Home Win", color="#2ECC71")
ax.bar(x,   comp_res["Draw"],     w, label="Draw",     color="#F39C12")
ax.bar(x+w, comp_res["Away Win"], w, label="Away Win", color="#E74C3C")
    """)
    comp_res = fb_matches.groupby("competition")["result"].value_counts().unstack(fill_value=0)
    x = np.arange(len(comp_res)); w = 0.25
    fig, ax = plt.subplots(figsize=(10, 4), facecolor=DARK)
    ax.set_facecolor(CARD)
    for offset, res_type, clr in [
        (-w, "Home Win", "#2ECC71"), (0, "Draw", "#F39C12"), (w, "Away Win", "#E74C3C")
    ]:
        vals = comp_res[res_type].values if res_type in comp_res.columns \
               else np.zeros(len(comp_res))
        ax.bar(x + offset, vals, w, label=res_type, color=clr)
    ax.set_xticks(x); ax.set_xticklabels(comp_res.index, color=WHITE, fontsize=9)
    ax.tick_params(colors=WHITE)
    ax.set_title("Football Match Results by Competition", color=WHITE, pad=10)
    ax.set_ylabel("Matches", color=WHITE)
    ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=WHITE)
    ax.grid(axis="y", color=GRID, linestyle="--", alpha=0.4)
    for spine in ax.spines.values(): spine.set_edgecolor(GRID)
    plt.tight_layout(); _show(fig)

    # 5. Pie — toss decision
    st.markdown("### 5 · Pie Chart — Toss Decision Distribution")
    _code("""
toss = matches["toss_decision"].value_counts()
ax.pie(toss.values, labels=toss.index, autopct="%1.1f%%",
       colors=["#00D4FF","#FF6B35"])
    """)
    toss = matches["toss_decision"].value_counts()
    fig, ax = plt.subplots(figsize=(5, 5), facecolor=DARK)
    ax.set_facecolor(DARK)
    wedges, texts, ats = ax.pie(
        toss.values, labels=toss.index, autopct="%1.1f%%", startangle=90,
        colors=[ACCENT, ACCENT2], wedgeprops=dict(edgecolor=DARK, linewidth=2),
    )
    for t in texts:  t.set_color(WHITE)
    for at in ats:   at.set_color(DARK); at.set_fontweight("bold")
    ax.set_title("Toss Decision — Bat vs Field", color=WHITE, pad=12)
    col1, col2, col3 = st.columns([1,2,1])
    with col2: _show(fig)


# ══════════════════════════════════════════════════════════════════════════════
#  5. SEABORN
# ══════════════════════════════════════════════════════════════════════════════
def _seaborn_tab():
    st.markdown("## 🎨 Seaborn — Statistical Visualization")
    st.markdown("""<div class="info-box">
      Seaborn builds on Matplotlib for statistically informative charts.
      All charts use the actual sports datasets.
    </div>""", unsafe_allow_html=True)

    _mpl_style()
    sns.set_theme(style="darkgrid", rc={
        "axes.facecolor": CARD, "figure.facecolor": DARK,
        "axes.edgecolor": GRID, "grid.color": GRID,
        "text.color": WHITE, "axes.labelcolor": WHITE,
        "xtick.color": WHITE, "ytick.color": WHITE,
    })
    matches    = load_cricket_matches()
    player_agg = load_player_agg()
    team_stats = load_team_stats()
    bad_agg    = load_badminton_player_agg()
    fb_matches = load_football_matches()
    has_score  = _has(matches, "team1_score")

    # 1. Heatmap — correlation matrix
    st.markdown("### 1 · Heatmap — Correlation Matrix (Match Variables)")
    _code("""
corr = matches[available_numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    """)
    num_candidates = ["team1_score","team2_score","run_diff","batting_first_won",
                      "toss_match_win","team1_run_rate","win_by_runs","win_by_wickets"]
    corr_cols = [c for c in num_candidates if _has(matches, c)]
    if len(corr_cols) >= 3:
        corr = matches[corr_cols].corr()
        fig, ax = plt.subplots(figsize=(9, 6), facecolor=DARK)
        ax.set_facecolor(CARD)
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
                    linewidths=0.5, linecolor=DARK,
                    annot_kws={"size": 10, "color": WHITE},
                    cbar_kws={"shrink": 0.8})
        ax.set_title("Correlation Matrix — Cricket Match Variables", color=WHITE, pad=12)
        ax.tick_params(colors=WHITE)
        plt.tight_layout(); _show(fig)
    else:
        st.info("Not enough numeric columns for correlation heatmap.")

    # 2. Box plot — format vs metric
    st.markdown("### 2 · Box Plot — Distribution by Format")
    y_col = "team1_score" if has_score else "win_by_runs"
    _code(f"""
sns.boxplot(data=matches, x="format", y="{y_col}", palette=[...], ax=ax)
    """)
    fig, ax = plt.subplots(figsize=(9, 5), facecolor=DARK)
    ax.set_facecolor(CARD)
    palette = {f: c for f, c in zip(matches["format"].unique(), [ACCENT, ACCENT2, "#2ECC71", "#9B59B6"])}
    sns.boxplot(data=matches, x="format", y=y_col,
                palette=palette, width=0.5, ax=ax,
                flierprops=dict(marker="o", color=WHITE, markersize=3, alpha=0.5),
                medianprops=dict(color="#FFD700", linewidth=2))
    ax.set_title(f"Distribution of {y_col.replace('_',' ').title()} by Format",
                 color=WHITE, pad=12)
    ax.set_xlabel("Format", color=WHITE)
    ax.set_ylabel(y_col.replace("_"," ").title(), color=WHITE)
    ax.tick_params(colors=WHITE)
    for spine in ax.spines.values(): spine.set_edgecolor(GRID)
    plt.tight_layout(); _show(fig)

    # 3. Violin plot — football goals
    st.markdown("### 3 · Violin Plot — Football Goals per Competition")
    _code("""
sns.violinplot(data=fb_matches, x="competition", y="total_goals",
               inner="quartile", ax=ax)
    """)
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=DARK)
    ax.set_facecolor(CARD)
    sns.violinplot(data=fb_matches, x="competition", y="total_goals",
                   palette=[ACCENT, ACCENT2, "#2ECC71"], inner="quartile",
                   ax=ax, linewidth=1.5)
    ax.set_title("Total Goals Distribution by Competition", color=WHITE, pad=12)
    ax.set_xlabel("Competition", color=WHITE); ax.set_ylabel("Goals", color=WHITE)
    ax.tick_params(colors=WHITE)
    for spine in ax.spines.values(): spine.set_edgecolor(GRID)
    plt.tight_layout(); _show(fig)

    # 4. Bar plot — team win %
    st.markdown("### 4 · Bar Plot — Top 10 Teams by Win %")
    _code("""
sns.barplot(data=top_teams, y="team", x="win_pct", palette="Blues_r", ax=ax)
    """)
    top_teams = (team_stats[team_stats["format"]=="ALL"]
                 .nlargest(10,"win_pct").sort_values("win_pct"))
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=DARK)
    ax.set_facecolor(CARD)
    bars = sns.barplot(data=top_teams, y="team", x="win_pct",
                       palette="Blues_r", ax=ax)
    for bar in bars.patches:
        ax.text(bar.get_width()+0.3, bar.get_y()+bar.get_height()/2,
                f"{bar.get_width():.1f}%", va="center", color=WHITE, fontsize=9)
    ax.set_title("Top 10 Teams by Win %", color=WHITE, pad=12)
    ax.set_xlabel("Win %", color=WHITE); ax.set_ylabel("", color=WHITE)
    ax.tick_params(colors=WHITE)
    for spine in ax.spines.values(): spine.set_edgecolor(GRID)
    plt.tight_layout(); _show(fig)

    # 5. Regplot — runs vs average
    st.markdown("### 5 · Scatter + Regression — Batting Average vs Total Runs")
    _code("""
sns.regplot(data=player_agg[player_agg["total_runs"]>100],
            x="bat_avg", y="total_runs",
            scatter_kws={"color":"#00D4FF"},
            line_kws={"color":"#FF6B35"}, ax=ax)
    """)
    top_bat = player_agg[player_agg["total_runs"]>100].copy()
    fig, ax = plt.subplots(figsize=(9, 5), facecolor=DARK)
    ax.set_facecolor(CARD)
    sns.regplot(data=top_bat, x="bat_avg", y="total_runs",
                scatter_kws={"alpha":0.65,"color":ACCENT,"s":60,"edgecolor":"none"},
                line_kws={"color":ACCENT2,"linewidth":2.5,"linestyle":"--"}, ax=ax)
    ax.set_title("Batting Average vs Total Runs (with Regression Line)", color=WHITE, pad=12)
    ax.set_xlabel("Batting Average", color=WHITE)
    ax.set_ylabel("Total Runs", color=WHITE)
    ax.tick_params(colors=WHITE)
    for spine in ax.spines.values(): spine.set_edgecolor(GRID)
    plt.tight_layout(); _show(fig)

    # 6. Count plot — badminton players by country
    st.markdown("### 6 · Count Plot — Badminton Players per Country")
    _code("""
sns.countplot(data=bad_agg, x="country",
              order=bad_agg["country"].value_counts().index, ax=ax)
    """)
    fig, ax = plt.subplots(figsize=(9, 4), facecolor=DARK)
    ax.set_facecolor(CARD)
    order = bad_agg["country"].value_counts().index.tolist()
    sns.countplot(data=bad_agg, x="country", order=order, palette="cool", ax=ax)
    for bar in ax.patches:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
                str(int(bar.get_height())), ha="center", va="bottom",
                color=WHITE, fontsize=10, fontweight="bold")
    ax.set_title("Players per Country (Badminton)", color=WHITE, pad=12)
    ax.set_xlabel("Country", color=WHITE); ax.set_ylabel("Players", color=WHITE)
    ax.tick_params(colors=WHITE)
    for spine in ax.spines.values(): spine.set_edgecolor(GRID)
    plt.tight_layout(); _show(fig)

    # 7. Pair plot — available numeric match variables
    st.markdown("### 7 · Pair Plot — Cricket Match Variable Relationships")
    _code("""
subset = matches[available_numeric_cols].sample(300, random_state=42)
sns.pairplot(subset, diag_kind="kde")
    """)
    pp_cols = [c for c in ["win_by_runs","win_by_wickets","batting_first_won",
                            "toss_match_win","team1_score","run_diff"]
               if _has(matches, c)][:4]   # max 4 cols for speed
    if len(pp_cols) >= 2:
        subset = matches[pp_cols].dropna().sample(
            min(300, len(matches)), random_state=42)
        with st.spinner("Rendering pair plot…"):
            g = sns.pairplot(subset, diag_kind="kde",
                             plot_kws={"alpha":0.4,"color":ACCENT,"edgecolor":"none","s":20},
                             diag_kws={"color":ACCENT2,"fill":True,"alpha":0.6})
            g.figure.patch.set_facecolor(DARK)
            for ax_row in g.axes:
                for ax in ax_row:
                    ax.set_facecolor(CARD)
                    ax.tick_params(colors=WHITE)
                    ax.xaxis.label.set_color(WHITE)
                    ax.yaxis.label.set_color(WHITE)
                    for spine in ax.spines.values(): spine.set_edgecolor(GRID)
            g.figure.suptitle("Pairwise Relationships — Cricket Match Variables",
                               color=WHITE, y=1.01, fontsize=13)
            plt.tight_layout(); _show(g.figure)
    else:
        st.info("Not enough numeric columns for pair plot with current dataset.")


# ══════════════════════════════════════════════════════════════════════════════
#  6. VISUALIZATION OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
def _visualization_tab():
    st.markdown("## 📊 Data Visualization — Concept Summary")
    st.markdown("""<div class="info-box">
      This project uses three visualization libraries across different contexts.
    </div>""", unsafe_allow_html=True)

    st.markdown("### Library Comparison")
    lib_table = pd.DataFrame({
        "Library":         ["Matplotlib",      "Seaborn",                    "Plotly"],
        "Type":            ["Static",           "Statistical (on Matplotlib)","Interactive"],
        "Best For":        ["Full control, publication charts",
                            "Distributions, correlations, regression",
                            "Web dashboards, hover, zoom, pan"],
        "Charts Used":     ["Line, Bar, Histogram, Grouped Bar, Pie",
                            "Heatmap, Boxplot, Violin, Regplot, Countplot, Pairplot",
                            "Line, Bar, Scatter, Donut, Heatmap, Radar, ROC, Confusion Matrix"],
        "In This Project": ["✅ Libraries + EDA", "✅ Libraries + EDA", "✅ All 14 pages"],
    })
    st.dataframe(lib_table, use_container_width=True, hide_index=True)

    st.markdown("### Chart Types Used")
    for icon_name, desc in [
        ("📈 Line Chart",       "Win % trend, score trend, year-wise titles"),
        ("📊 Bar Chart",        "Team wins, player runs, goal scorers, medal tallies"),
        ("📊 Grouped Bar",      "W/D/L per team, goals for/against, medals by type"),
        ("📊 Stacked Bar",      "Medal breakdown Gold/Silver/Bronze by country"),
        ("🍩 Donut / Pie",      "Win/Loss split, format distribution, toss decisions"),
        ("🔵 Scatter Plot",     "Runs vs SR, batting avg vs total runs"),
        ("🌡️ Heatmap",          "Correlation matrix, team win% by season"),
        ("🕷️ Radar / Spider",   "Player and team normalised comparison"),
        ("📦 Box Plot",         "Score/margin distribution across formats (Seaborn)"),
        ("🎻 Violin Plot",      "Goals distribution per football competition (Seaborn)"),
        ("📉 ROC Curve",        "ML model AUC comparison"),
        ("🔲 Confusion Matrix", "ML prediction accuracy breakdown"),
        ("📊 Histogram",        "Score frequency, innings distribution, margins"),
        ("🔗 Pair Plot",        "Pairwise variable correlations (Seaborn)"),
        ("📉 Win-Loss Bar",     "Last 10 match results visual"),
    ]:
        st.markdown(f"""
        <div style="display:flex;gap:14px;padding:7px 0;border-bottom:1px solid #1A1E2E;">
          <span style="color:#00D4FF;font-size:13px;font-weight:600;min-width:180px;">{icon_name}</span>
          <span style="color:#aaa;font-size:13px;">{desc}</span>
        </div>""", unsafe_allow_html=True)

    st.markdown("### Visualization Principles Applied")
    for principle, desc in [
        ("Purpose",        "Every chart answers a specific analytical question"),
        ("Dark Theme",     "Consistent #0E1117 background, #00D4FF accent across all libraries"),
        ("Labels",         "Axes labeled, values annotated directly on bars"),
        ("Colour Coding",  "Green=Win, Red=Loss, Gold/Silver/Bronze for medals"),
        ("Interactivity",  "Plotly: hover tooltips, zoom, pan, click-to-filter legend"),
        ("Comparison",     "Grouped bars, radar charts, side-by-side layouts"),
        ("Trend Analysis", "Line charts with markers show time-series patterns"),
        ("Distribution",   "Histograms, box plots, violin plots reveal data spread"),
    ]:
        st.markdown(f"""
        <div style="background:#1A1E2E;border-radius:7px;padding:10px 16px;
                    margin:5px 0;border-left:3px solid #00D4FF;">
          <strong style="color:#00D4FF;font-size:13px;">{principle}</strong>
          <span style="color:#aaa;font-size:13px;margin-left:12px;">{desc}</span>
        </div>""", unsafe_allow_html=True)
