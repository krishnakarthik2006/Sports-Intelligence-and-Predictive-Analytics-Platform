"""
Real Data Preprocessing Pipeline
===================================
Reads local CSV snapshots from data/real/ and produces clean,
feature-engineered datasets in data/processed/.

SOURCE FILES:
  matches.csv                  - IPL match results         1,095 rows
  deliveries.csv               - IPL ball-by-ball        260,920 rows
  ODI_Match_Data.csv           - ODI ball-by-ball      1,265,103 source rows;
                                 selects up to 600 recent match IDs
  2020-2021.csv                - EPL match results          380 rows
"""

import os
import gc
import sys
import warnings
import pandas as pd
import numpy as np
from utils.data_validation import ensure_range

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL = os.path.join(BASE, "data", "real")
PROC = os.path.join(BASE, "data", "processed")
os.makedirs(PROC, exist_ok=True)

# ---- Preprocessing log -------------------------------------------------------
_log = []

def _l(dataset, step, description, before=None, after=None):
    removed = (before - after) if (before is not None and after is not None) else None
    _log.append(dict(dataset=dataset, step=step, description=description,
                     records_before=before, records_after=after, records_removed=removed))
    note = f"  [{dataset}] {step}: {description}"
    if removed is not None:
        note += f"  |  removed {removed:,}"
    print(note, flush=True)

def rp(f): return os.path.join(REAL, f)
def pp(f): return os.path.join(PROC, f)


# ==============================================================================
#  TASK 2 - IPL MATCHES  (matches.csv)
# ==============================================================================

def process_ipl_matches():
    print("\n=== IPL MATCHES ===", flush=True)
    df = pd.read_csv(rp("matches.csv"))
    _l("ipl_matches", "Load", "Read matches.csv", len(df), len(df))

    # Rename
    df.rename(columns={"id": "match_id", "match_type": "stage",
                        "result_margin": "margin_value"}, inplace=True)

    # Types
    df["date"]         = pd.to_datetime(df["date"], errors="coerce")
    df["season"]       = df["season"].astype(str).str[:4].astype(int)
    df["target_runs"]  = pd.to_numeric(df["target_runs"],  errors="coerce").fillna(0).astype(int)
    df["margin_value"] = pd.to_numeric(df["margin_value"], errors="coerce").fillna(0)
    _l("ipl_matches", "Type Correction", "Parsed date, extracted season year, cast numerics")

    # Missing values
    n = len(df)
    df.dropna(subset=["team1", "team2", "date", "venue"], inplace=True)
    df["city"]             = df["city"].fillna(df["venue"].str.split(",").str[-1].str.strip())
    df["winner"]           = df["winner"].fillna("No Result")
    df["player_of_match"]  = df["player_of_match"].fillna("Unknown")
    df["method"]           = df["method"].fillna("Normal")
    _l("ipl_matches", "Missing Values", "Dropped rows missing team/date/venue; filled city/winner/method", n, len(df))

    # Duplicates
    n = len(df)
    df.drop_duplicates(subset=["match_id"], inplace=True)
    _l("ipl_matches", "Duplicates", "Removed duplicate match_ids", n, len(df))

    # Standardise team names
    renames = {
        "Delhi Daredevils":        "Delhi Capitals",
        "Kings XI Punjab":         "Punjab Kings",
        "Deccan Chargers":         "Sunrisers Hyderabad",
        "Pune Warriors":           "Rising Pune Supergiant",
        "Rising Pune Supergiants": "Rising Pune Supergiant",
    }
    for col in ["team1", "team2", "toss_winner", "winner"]:
        df[col] = df[col].replace(renames)
    _l("ipl_matches", "Standardise Names", "Unified historical franchise name changes (DDvsDC, KXIPvsPBKS, DvsSH)")

    # Feature engineering
    df["year"]               = df["date"].dt.year
    df["month"]              = df["date"].dt.month
    df["month_name"]         = df["date"].dt.strftime("%b")
    df["format"]             = "T20"
    df["tournament"]         = "IPL " + df["season"].astype(str)
    df["toss_match_win"]     = (df["toss_winner"] == df["winner"]).astype(int)
    df["toss_field_first"]   = (df["toss_decision"] == "field").astype(int)
    df["batting_first_team"] = np.where(
        df["toss_decision"] == "bat", df["toss_winner"],
        np.where(df["toss_winner"] == df["team1"], df["team2"], df["team1"])
    )
    df["batting_first_won"]  = (df["batting_first_team"] == df["winner"]).astype(int)
    df["win_by_runs"]        = np.where(df["result"] == "runs",    df["margin_value"], 0)
    df["win_by_wickets"]     = np.where(df["result"] == "wickets", df["margin_value"], 0)
    df["is_no_result"]       = (df["winner"] == "No Result").astype(int)
    _l("ipl_matches", "Feature Engineering",
       "Added year/month/format/tournament/toss_flags/batting_first/win_type")

    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"  -> IPL matches: {len(df):,} rows x {df.shape[1]} cols", flush=True)
    return df


# ==============================================================================
#  TASK 2 - IPL DELIVERIES  (deliveries.csv)
# ==============================================================================

def process_ipl_deliveries():
    print("\n=== IPL DELIVERIES ===", flush=True)
    df = pd.read_csv(rp("deliveries.csv"))
    _l("ipl_deliveries", "Load", "Read deliveries.csv", len(df), len(df))

    num_cols = ["batsman_runs", "extra_runs", "total_runs",
                "is_wicket", "over", "ball", "inning"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    ensure_range(df, "batsman_runs", minimum=0)
    ensure_range(df, "total_runs", minimum=0)
    _l("ipl_deliveries", "Type Correction", "Cast all numeric columns")

    n = len(df)
    df.dropna(subset=["match_id", "batter", "bowler", "batting_team"], inplace=True)
    df["extras_type"]      = df["extras_type"].fillna("none")
    df["player_dismissed"] = df["player_dismissed"].fillna("")
    df["dismissal_kind"]   = df["dismissal_kind"].fillna("")
    df["fielder"]          = df["fielder"].fillna("")
    _l("ipl_deliveries", "Missing Values",
       "Dropped rows missing match/batter/bowler; filled extra fields", n, len(df))

    # Feature flags
    df["is_four"]     = (df["batsman_runs"] == 4).astype(int)
    df["is_six"]      = (df["batsman_runs"] == 6).astype(int)
    df["is_wide"]     = (df["extras_type"] == "wides").astype(int)
    df["is_noball"]   = (df["extras_type"] == "noballs").astype(int)
    df["is_dot_ball"] = (df["total_runs"] == 0).astype(int)
    _l("ipl_deliveries", "Feature Engineering",
       "Added is_four/six/wide/noball/dot_ball flags")

    df.reset_index(drop=True, inplace=True)
    print(f"  -> IPL deliveries: {len(df):,} rows x {df.shape[1]} cols", flush=True)
    return df


# ==============================================================================
#  BUILD PLAYER STATS FROM DELIVERIES
# ==============================================================================

def build_player_stats_from_deliveries(deliveries, matches):
    print("\n=== PLAYER STATS (from deliveries) ===", flush=True)

    # --- Batting per match per batter ---
    bat = deliveries.groupby(["match_id", "batter", "batting_team"]).agg(
        bat_runs     = ("batsman_runs", "sum"),
        bat_balls    = ("ball",         "count"),
        bat_fours    = ("is_four",      "sum"),
        bat_sixes    = ("is_six",       "sum"),
        is_dismissed = ("is_wicket",    "max"),
    ).reset_index()
    bat.rename(columns={"batter": "player", "batting_team": "team"}, inplace=True)

    # --- Bowling per match per bowler (legal balls only) ---
    legal = deliveries[deliveries["is_wide"] == 0].copy()
    bowl = legal.groupby(["match_id", "bowler", "bowling_team"]).agg(
        bowl_balls   = ("ball",        "count"),
        bowl_runs    = ("total_runs",  "sum"),
        bowl_wickets = ("is_wicket",   "sum"),
        bowl_dots    = ("is_dot_ball", "sum"),
    ).reset_index()
    bowl.rename(columns={"bowler": "player", "bowling_team": "opp_bowl_team"}, inplace=True)
    bowl["bowl_overs"] = (bowl["bowl_balls"] // 6
                          + (bowl["bowl_balls"] % 6) / 10).round(1)

    # --- Match metadata ---
    meta = matches[["match_id", "season", "date", "venue", "tournament",
                    "format", "year", "team1", "team2", "winner"]].copy()

    # Merge batting with metadata
    bat = bat.merge(meta, on="match_id", how="left")
    bat["opponent"] = np.where(
        bat["team"] == bat["team1"], bat["team2"], bat["team1"]
    )
    bat["player_won"] = (bat["team"] == bat["winner"]).astype(int)

    # Merge bowling into batting
    merged = bat.merge(
        bowl[["match_id", "player", "bowl_overs", "bowl_runs",
              "bowl_wickets", "bowl_dots", "bowl_balls"]],
        on=["match_id", "player"], how="left"
    )
    for col in ["bowl_overs", "bowl_runs", "bowl_wickets", "bowl_dots", "bowl_balls"]:
        merged[col] = merged[col].fillna(0)

    # Derived metrics
    merged["bat_strike_rate"] = np.where(
        merged["bat_balls"] > 0,
        (merged["bat_runs"] / merged["bat_balls"] * 100).round(2), 0.0
    )
    merged["is_fifty"]       = (merged["bat_runs"] >= 50).astype(int)
    merged["is_hundred"]     = (merged["bat_runs"] >= 100).astype(int)
    merged["is_duck"]        = ((merged["bat_runs"] == 0) &
                                 (merged["is_dismissed"] == 1)).astype(int)
    merged["bowl_economy"]   = np.where(
        merged["bowl_overs"] > 0,
        (merged["bowl_runs"] / merged["bowl_overs"]).round(2), 0.0
    )
    merged["is_four_wicket"] = (merged["bowl_wickets"] >= 4).astype(int)
    merged["is_five_wicket"] = (merged["bowl_wickets"] >= 5).astype(int)
    merged["role"] = np.where(
        (merged["bat_balls"] >= 6) & (merged["bowl_balls"] >= 6), "All-Rounder",
        np.where(merged["bat_balls"] >= 6, "Batsman",
        np.where(merged["bowl_balls"] >= 6, "Bowler", "Batsman"))
    )

    merged.sort_values(["player", "date"], inplace=True)
    merged.reset_index(drop=True, inplace=True)
    _l("player_stats", "Aggregation",
       f"Built per-match stats from {len(deliveries):,} deliveries -> {len(merged):,} rows")
    print(f"  -> Player stats: {len(merged):,} rows x {merged.shape[1]} cols", flush=True)
    return merged


# ==============================================================================
#  TASK 3 - ODI DATA  (ODI_Match_Data.csv)
# ==============================================================================

def process_odi_data():
    """
    Runs ODI processing in a separate subprocess to avoid memory conflicts
    with the IPL deliveries already loaded. Reads results from saved CSVs.
    """
    import subprocess
    print("\n=== ODI DATA (subprocess) ===", flush=True)
    script = os.path.join(BASE, "utils", "process_odi_subprocess.py")
    result = subprocess.run(
        [sys.executable, script],
        capture_output=False,
        text=True,
        cwd=BASE
    )
    if result.returncode != 0:
        print(f"  [WARN] ODI subprocess returned code {result.returncode}", flush=True)

    # Read the results written by the subprocess
    odi_m_path  = pp("odi_matches.csv")
    odi_ps_path = pp("odi_player_stats.csv")

    if os.path.exists(odi_m_path) and os.path.exists(odi_ps_path):
        odi_m  = pd.read_csv(odi_m_path,  parse_dates=["date"])
        odi_ps = pd.read_csv(odi_ps_path, parse_dates=["date"])
        _l("odi_data", "Load (subprocess)",
           f"Read {len(odi_m):,} ODI matches + {len(odi_ps):,} player rows from subprocess output",
           len(odi_m), len(odi_m))
        print(f"  -> ODI matches: {len(odi_m):,} | ODI player stats: {len(odi_ps):,}", flush=True)
        return odi_m, odi_ps
    else:
        print("  [WARN] ODI subprocess did not produce output files. Skipping ODI.", flush=True)
        return pd.DataFrame(), pd.DataFrame()
    id_df["start_date"] = pd.to_datetime(id_df["start_date"], errors="coerce")
    recent_ids = set(
        id_df.sort_values("start_date", ascending=False)
             .drop_duplicates("match_id")
             .head(600)["match_id"].tolist()
    )
    del id_df
    gc.collect()
    print(f"  Selected {len(recent_ids)} match IDs", flush=True)

    # Read only needed columns, no dtype forcing
    use_cols = ["match_id", "season", "start_date", "venue", "innings",
                "batting_team", "bowling_team", "striker", "bowler",
                "runs_off_bat", "extras", "wides", "noballs",
                "wicket_type", "player_dismissed"]

    print("  Step 2: reading chunks...", flush=True)
    kept = []
    for i, chunk in enumerate(pd.read_csv(
            rp("ODI_Match_Data.csv"),
            usecols=use_cols,
            low_memory=False,
            chunksize=150_000)):
        sub = chunk[chunk["match_id"].isin(recent_ids)].copy()
        if len(sub) > 0:
            kept.append(sub)
        print(f"  chunk {i+1}: {len(chunk):,} read | {len(sub):,} kept", flush=True)

    df = pd.concat(kept, ignore_index=True)
    del kept
    gc.collect()
    _l("odi_data", "Load",
       f"Loaded {len(df):,} deliveries from {df['match_id'].nunique()} ODI matches",
       len(df), len(df))

    # Type correction - use actual dtypes from file (no forcing)
    df["start_date"]   = pd.to_datetime(df["start_date"], errors="coerce")
    df["runs_off_bat"] = pd.to_numeric(df["runs_off_bat"], errors="coerce").fillna(0).astype(int)
    df["extras"]       = pd.to_numeric(df["extras"],       errors="coerce").fillna(0).astype(int)
    df["wides"]        = pd.to_numeric(df["wides"],        errors="coerce").fillna(0)
    df["noballs"]      = pd.to_numeric(df["noballs"],      errors="coerce").fillna(0)
    # wicket_type is float NaN = no wicket, string = dismissal type
    df["wicket_type"]      = df["wicket_type"].fillna("").astype(str).str.strip().replace("nan", "")
    df["player_dismissed"] = df["player_dismissed"].fillna("").astype(str).str.strip().replace("nan", "")
    _l("odi_data", "Type Correction",
       "Parsed dates, cast numerics, normalised wicket_type/player_dismissed strings")

    # Missing values
    n = len(df)
    df.dropna(subset=["batting_team", "bowling_team", "striker", "bowler"], inplace=True)
    _l("odi_data", "Missing Values", "Dropped rows missing critical fields", n, len(df))

    # Feature flags
    df["total_runs"] = df["runs_off_bat"] + df["extras"]
    df["is_wicket"]  = (df["wicket_type"] != "").astype(int)
    df["is_four"]    = (df["runs_off_bat"] == 4).astype(int)
    df["is_six"]     = (df["runs_off_bat"] == 6).astype(int)
    df["is_wide"]    = (df["wides"] > 0).astype(int)
    df["is_dot"]     = (df["total_runs"] == 0).astype(int)
    df["year"]       = df["start_date"].dt.year
    _l("odi_data", "Feature Engineering",
       "Added total_runs, is_wicket/four/six/wide/dot, year")

    # --- Match-level aggregation ---
    print("  Building match-level summary...", flush=True)
    df["legal_ball"] = (df["is_wide"] == 0).astype("int8")
    match_sum = df.groupby(
        ["match_id", "innings", "batting_team", "bowling_team",
         "start_date", "venue", "year"],
        observed=True, sort=False
    ).agg(
        runs    = ("runs_off_bat", "sum"),
        extras  = ("extras",       "sum"),
        wickets = ("is_wicket",    "sum"),
        balls   = ("legal_ball",   "sum"),
        fours   = ("is_four",      "sum"),
        sixes   = ("is_six",       "sum"),
    ).reset_index()
    match_sum["total_runs"] = match_sum["runs"] + match_sum["extras"]
    match_sum["overs"]      = (match_sum["balls"] / 6).round(1)
    match_sum["run_rate"]   = np.where(
        match_sum["overs"] > 0,
        (match_sum["total_runs"] / match_sum["overs"]).round(2), 0.0
    )

    inn1 = match_sum[match_sum["innings"] == 1].copy()
    inn2 = match_sum[match_sum["innings"] == 2].copy()

    odi_m = inn1.merge(
        inn2[["match_id", "batting_team", "total_runs", "wickets", "run_rate"]],
        on="match_id", suffixes=("_i1", "_i2"), how="inner"
    )
    odi_m.rename(columns={
        "batting_team_x":  "team1",
        "batting_team_y":  "team2",
        "total_runs_i1":   "team1_score",
        "total_runs_i2":   "team2_score",
        "wickets_i1":      "team1_wickets",
        "wickets_i2":      "team2_wickets",
        "run_rate_i1":     "team1_run_rate",
        "run_rate_i2":     "team2_run_rate",
    }, inplace=True)

    odi_m["winner"]           = np.where(
        odi_m["team1_score"] > odi_m["team2_score"],
        odi_m["team1"], odi_m["team2"]
    )
    odi_m["run_diff"]         = odi_m["team1_score"] - odi_m["team2_score"]
    odi_m["batting_first_won"]= (odi_m["team1"] == odi_m["winner"]).astype(int)
    odi_m["format"]           = "ODI"
    odi_m["tournament"]       = "International ODI"
    odi_m["toss_winner"]      = odi_m["team1"]
    odi_m["toss_decision"]    = "bat"
    odi_m["toss_match_win"]   = odi_m["batting_first_won"]
    odi_m["batting_first_team"]= odi_m["team1"]
    odi_m["is_no_result"]     = 0
    odi_m["win_by_runs"]      = np.where(odi_m["run_diff"] > 0, odi_m["run_diff"], 0)
    odi_m["win_by_wickets"]   = np.where(odi_m["run_diff"] < 0,
                                          10 - odi_m["team2_wickets"], 0)
    odi_m["month"]            = odi_m["start_date"].dt.month
    odi_m["month_name"]       = odi_m["start_date"].dt.strftime("%b")
    odi_m["date"]             = odi_m["start_date"]
    odi_m["match_id"]         = odi_m["match_id"].astype(str) + "_odi"
    odi_m["season"]           = odi_m["year"]
    odi_m["stage"]            = "International"
    odi_m["player_of_match"]  = "Unknown"
    odi_m["city"]             = odi_m["venue"].str.split(",").str[-1].str.strip()
    odi_m["toss_field_first"] = 0
    _l("odi_data", "Match Aggregation",
       f"Built {len(odi_m):,} ODI match records from {len(df):,} deliveries")

    # --- Player stats ---
    print("  Building ODI player stats...", flush=True)
    need = ["match_id", "batting_team", "bowling_team",
            "start_date", "year", "venue", "striker", "bowler",
            "runs_off_bat", "is_wicket", "is_four", "is_six",
            "is_wide", "is_dot", "total_runs"]
    ps   = df[[c for c in need if c in df.columns]].copy()
    lgps = ps[ps["is_wide"] == 0].copy()

    bat_o = ps.groupby(
        ["match_id", "striker", "batting_team",
         "start_date", "year", "venue"],
        observed=True, sort=False
    ).agg(
        bat_runs     = ("runs_off_bat", "sum"),
        bat_balls    = ("is_wide",      lambda x: (x == 0).sum()),
        bat_fours    = ("is_four",      "sum"),
        bat_sixes    = ("is_six",       "sum"),
        is_dismissed = ("is_wicket",    "max"),
    ).reset_index()
    bat_o.rename(columns={"striker": "player", "batting_team": "team"}, inplace=True)
    gc.collect()

    bwl_o = lgps.groupby(
        ["match_id", "bowler", "bowling_team",
         "start_date", "year", "venue"],
        observed=True, sort=False
    ).agg(
        bowl_balls   = ("total_runs", "count"),
        bowl_runs    = ("total_runs", "sum"),
        bowl_wickets = ("is_wicket",  "sum"),
        bowl_dots    = ("is_dot",     "sum"),
    ).reset_index()
    bwl_o.rename(columns={"bowler": "player", "bowling_team": "opp_bowl_team"}, inplace=True)
    bwl_o["bowl_overs"] = (bwl_o["bowl_balls"] // 6
                           + (bwl_o["bowl_balls"] % 6) / 10).round(1)
    del ps, lgps
    gc.collect()

    odi_ps = bat_o.merge(
        bwl_o[["match_id", "player", "bowl_overs", "bowl_runs",
               "bowl_wickets", "bowl_dots", "bowl_balls"]],
        on=["match_id", "player"], how="left"
    )
    for c in ["bowl_overs", "bowl_runs", "bowl_wickets", "bowl_dots", "bowl_balls"]:
        odi_ps[c] = odi_ps[c].fillna(0)

    # Build opponent map from odi_m
    mid_map = odi_m.set_index("match_id")[["team1", "team2", "winner"]].to_dict("index")

    def _opp(row):
        mid = str(row["match_id"]) + "_odi"
        info = mid_map.get(mid, {})
        return info.get("team2", "Unknown") if row["team"] == info.get("team1", "") \
               else info.get("team1", "Unknown")

    def _won(row):
        mid = str(row["match_id"]) + "_odi"
        info = mid_map.get(mid, {})
        return 1 if row["team"] == info.get("winner", "") else 0

    odi_ps["opponent"]   = odi_ps.apply(_opp, axis=1)
    odi_ps["player_won"] = odi_ps.apply(_won, axis=1)

    odi_ps["bat_strike_rate"] = np.where(
        odi_ps["bat_balls"] > 0,
        (odi_ps["bat_runs"] / odi_ps["bat_balls"] * 100).round(2), 0.0
    )
    odi_ps["is_fifty"]       = (odi_ps["bat_runs"] >= 50).astype(int)
    odi_ps["is_hundred"]     = (odi_ps["bat_runs"] >= 100).astype(int)
    odi_ps["is_duck"]        = ((odi_ps["bat_runs"] == 0) &
                                 (odi_ps["is_dismissed"] == 1)).astype(int)
    odi_ps["bowl_economy"]   = np.where(
        odi_ps["bowl_overs"] > 0,
        (odi_ps["bowl_runs"] / odi_ps["bowl_overs"]).round(2), 0.0
    )
    odi_ps["is_four_wicket"] = (odi_ps["bowl_wickets"] >= 4).astype(int)
    odi_ps["is_five_wicket"] = (odi_ps["bowl_wickets"] >= 5).astype(int)
    odi_ps["role"] = np.where(
        (odi_ps["bat_balls"] >= 10) & (odi_ps["bowl_balls"] >= 6), "All-Rounder",
        np.where(odi_ps["bat_balls"] >= 10, "Batsman",
        np.where(odi_ps["bowl_balls"] >= 6, "Bowler", "Batsman"))
    )
    odi_ps["format"]     = "ODI"
    odi_ps["tournament"] = "International ODI"
    odi_ps["date"]       = odi_ps["start_date"]
    odi_ps["season"]     = odi_ps["year"]
    odi_ps["match_id"]   = odi_ps["match_id"].astype(str) + "_odi"

    _l("odi_data", "Player Stats Aggregation",
       f"Built {len(odi_ps):,} ODI player-match rows")
    print(f"  -> ODI matches: {len(odi_m):,} | ODI player stats: {len(odi_ps):,}", flush=True)
    return odi_m, odi_ps


# ==============================================================================
#  TASK 4 - EPL  (2020-2021.csv)
# ==============================================================================

def process_epl_matches():
    print("\n=== EPL MATCHES ===", flush=True)
    df = pd.read_csv(rp("2020-2021.csv"), encoding="latin1")
    _l("epl_matches", "Load", "Read 2020-2021.csv", len(df), len(df))

    df.rename(columns={
        "HomeTeam": "home_team", "AwayTeam": "away_team",
        "FTHG": "home_goals",   "FTAG": "away_goals",   "FTR": "ftr",
        "HTHG": "ht_home_goals","HTAG": "ht_away_goals","HTR": "ht_result",
        "HS":   "home_shots",   "AS":   "away_shots",
        "HST":  "home_shots_target","AST": "away_shots_target",
        "HF":   "home_fouls",   "AF":   "away_fouls",
        "HC":   "home_corners", "AC":   "away_corners",
        "HY":   "home_yellow",  "AY":   "away_yellow",
        "HR":   "home_red",     "AR":   "away_red",
    }, inplace=True)

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    num_cols = ["home_goals","away_goals","ht_home_goals","ht_away_goals",
                "home_shots","away_shots","home_shots_target","away_shots_target",
                "home_fouls","away_fouls","home_corners","away_corners",
                "home_yellow","away_yellow","home_red","away_red"]
    for col in num_cols:
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            df[col] = values if col in ["home_goals", "away_goals"] else values.fillna(0).astype(int)
    _l("epl_matches", "Type Correction", "Parsed Date, cast all numeric cols")

    # Keep only core columns - drop betting odds
    core = ["Date","home_team","away_team","home_goals","away_goals","ftr",
            "ht_home_goals","ht_away_goals","ht_result",
            "home_shots","away_shots","home_shots_target","away_shots_target",
            "home_fouls","away_fouls","home_corners","away_corners",
            "home_yellow","away_yellow","home_red","away_red"]
    df = df[[c for c in core if c in df.columns]].copy()
    _l("epl_matches", "Column Selection",
       f"Kept {len(df.columns)} core cols, dropped betting/odds cols")

    n = len(df)
    df.dropna(subset=["home_team","away_team","home_goals","away_goals","ftr"], inplace=True)
    _l("epl_matches", "Missing Values",
       "Dropped rows missing team/goals/result", n, len(df))
    ensure_range(df, "home_goals", minimum=0)
    ensure_range(df, "away_goals", minimum=0)
    df["home_goals"] = df["home_goals"].astype(int)
    df["away_goals"] = df["away_goals"].astype(int)

    # Feature engineering
    df["match_id"]     = range(1, len(df) + 1)
    df["season"]       = 2020
    df["year"]         = df["Date"].dt.year
    df["month"]        = df["Date"].dt.month
    df["competition"]  = "Premier League"
    df["date"]         = df["Date"]
    df["result"]       = df["ftr"].map({"H": "Home Win", "A": "Away Win", "D": "Draw"})
    df["winner"]       = np.where(df["ftr"]=="H", df["home_team"],
                         np.where(df["ftr"]=="A", df["away_team"], "Draw"))
    df["home_win"]     = (df["ftr"] == "H").astype(int)
    df["away_win"]     = (df["ftr"] == "A").astype(int)
    df["is_draw"]      = (df["ftr"] == "D").astype(int)
    df["total_goals"]  = df["home_goals"] + df["away_goals"]
    df["goal_diff"]    = df["home_goals"] - df["away_goals"]
    df["total_cards"]  = (df["home_yellow"] + df["away_yellow"]
                          + df["home_red"]   + df["away_red"])
    df["high_scoring"] = (df["total_goals"] >= 4).astype(int)
    total_sh = df["home_shots"] + df["away_shots"]
    df["home_possession_approx"] = np.where(
        total_sh > 0, (df["home_shots"] / total_sh * 100).round(1), 50.0
    )
    df["clean_sheet_home"] = (df["away_goals"] == 0).astype(int)
    df["clean_sheet_away"] = (df["home_goals"] == 0).astype(int)
    df["venue"] = df["home_team"] + " Stadium"
    _l("epl_matches", "Feature Engineering",
       "Added result/winner/win_flags/goal_diff/cards/high_scoring/possession/clean_sheets/venue")

    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"  -> EPL matches: {len(df):,} rows x {df.shape[1]} cols", flush=True)
    return df


def build_epl_team_stats(epl):
    teams = pd.unique(epl[["home_team","away_team"]].values.ravel())
    rows = []
    for t in teams:
        sub = epl[(epl["home_team"]==t)|(epl["away_team"]==t)]
        wins  = len(sub[sub["winner"]==t])
        draws = int(sub["is_draw"].sum())
        total = len(sub)
        gf = int(sub[sub["home_team"]==t]["home_goals"].sum()
                 + sub[sub["away_team"]==t]["away_goals"].sum())
        ga = int(sub[sub["home_team"]==t]["away_goals"].sum()
                 + sub[sub["away_team"]==t]["home_goals"].sum())
        cs = int(sub[sub["home_team"]==t]["clean_sheet_home"].sum()
                 + sub[sub["away_team"]==t]["clean_sheet_away"].sum())
        rows.append({"team":t,"competition":"Premier League",
                     "matches":total,"wins":wins,"draws":draws,
                     "losses":total-wins-draws,
                     "win_pct":round(wins/total*100,2) if total>0 else 0,
                     "goals_for":gf,"goals_against":ga,"goal_diff":gf-ga,
                     "goals_per_match":round(gf/total,2) if total>0 else 0,
                     "clean_sheets":cs,"points":wins*3+draws})
    return pd.DataFrame(rows).sort_values("points", ascending=False).reset_index(drop=True)


def build_epl_team_year(epl):
    teams = pd.unique(epl[["home_team","away_team"]].values.ravel())
    rows = []
    for t in teams:
        sub = epl[(epl["home_team"]==t)|(epl["away_team"]==t)]
        for yr, grp in sub.groupby("year"):
            wins  = len(grp[grp["winner"]==t])
            draws = int(grp["is_draw"].sum())
            total = len(grp)
            gf = int(grp[grp["home_team"]==t]["home_goals"].sum()
                     + grp[grp["away_team"]==t]["away_goals"].sum())
            ga = int(grp[grp["home_team"]==t]["away_goals"].sum()
                     + grp[grp["away_team"]==t]["home_goals"].sum())
            rows.append({"team":t,"year":int(yr),"matches":total,
                         "wins":wins,"draws":draws,"losses":total-wins-draws,
                         "win_pct":round(wins/total*100,2) if total>0 else 0,
                         "goals_for":gf,"goals_against":ga,
                         "points":wins*3+draws})
    return pd.DataFrame(rows).sort_values(["team","year"]).reset_index(drop=True)


# ==============================================================================
#  AGGREGATIONS
# ==============================================================================

def build_player_agg(ps):
    agg = ps.groupby(["player","team","role","format"]).agg(
        matches         = ("match_id",        "nunique"),
        innings         = ("bat_balls",        "count"),
        total_runs      = ("bat_runs",         "sum"),
        highest_score   = ("bat_runs",         "max"),
        total_balls     = ("bat_balls",        "sum"),
        total_fours     = ("bat_fours",        "sum"),
        total_sixes     = ("bat_sixes",        "sum"),
        fifties         = ("is_fifty",         "sum"),
        hundreds        = ("is_hundred",       "sum"),
        ducks           = ("is_duck",          "sum"),
        total_wickets   = ("bowl_wickets",     "sum"),
        total_bowl_runs = ("bowl_runs",        "sum"),
        total_overs     = ("bowl_overs",       "sum"),
        four_wickets    = ("is_four_wicket",   "sum"),
        five_wickets    = ("is_five_wicket",   "sum"),
        matches_won     = ("player_won",       "sum"),
    ).reset_index()
    agg["bat_avg"]      = np.where(agg["innings"]>0,
                                    (agg["total_runs"]/agg["innings"]).round(2), 0.0)
    agg["bat_sr"]       = np.where(agg["total_balls"]>0,
                                    (agg["total_runs"]/agg["total_balls"]*100).round(2), 0.0)
    agg["bowl_avg"]     = np.where(agg["total_wickets"]>0,
                                    (agg["total_bowl_runs"]/agg["total_wickets"]).round(2), np.nan)
    agg["bowl_economy"] = np.where(agg["total_overs"]>0,
                                    (agg["total_bowl_runs"]/agg["total_overs"]).round(2), np.nan)
    agg["win_pct"]      = np.where(agg["matches"]>0,
                                    (agg["matches_won"]/agg["matches"]*100).round(2), 0.0)
    return agg


def build_team_stats(matches):
    teams = pd.unique(matches[["team1","team2"]].values.ravel())
    rows = []
    for t in teams:
        for fmt in list(matches["format"].unique()) + ["ALL"]:
            sub = matches[(matches["team1"]==t)|(matches["team2"]==t)]
            if fmt != "ALL":
                sub = sub[sub["format"]==fmt]
            if len(sub) == 0:
                continue
            wins   = len(sub[sub["winner"]==t])
            losses = len(sub[(sub["winner"]!=t)&(sub["is_no_result"]==0)])
            total  = len(sub)
            rows.append({"team":t,"format":fmt,"matches":total,
                          "wins":wins,"losses":losses,
                          "draws":total-wins-losses,
                          "win_pct":round(wins/total*100,2) if total>0 else 0,
                          "toss_wins":len(sub[sub["toss_winner"]==t]),
                          "bat_first":len(sub[sub["batting_first_team"]==t]),
                          "bat_first_wins":len(sub[(sub["batting_first_team"]==t)
                                                    &(sub["winner"]==t)])})
    return pd.DataFrame(rows)


def build_team_year_stats(matches):
    teams = pd.unique(matches[["team1","team2"]].values.ravel())
    rows = []
    for t in teams:
        sub = matches[(matches["team1"]==t)|(matches["team2"]==t)]
        for yr, grp in sub.groupby("year"):
            wins  = len(grp[grp["winner"]==t])
            total = len(grp)
            rows.append({"team":t,"year":int(yr),"matches":total,
                          "wins":wins,"losses":total-wins,
                          "win_pct":round(wins/total*100,2) if total>0 else 0})
    return pd.DataFrame(rows).sort_values(["team","year"]).reset_index(drop=True)


def build_venue_stats(matches):
    rows = []
    for venue, grp in matches.groupby("venue"):
        total  = len(grp)
        bf_win = int(grp["batting_first_won"].sum())
        rows.append({"venue":venue,
                     "city":grp["city"].iloc[0] if "city" in grp.columns else "",
                     "matches_played":total,
                     "bat_first_wins":bf_win,
                     "chase_wins":total-bf_win,
                     "bat_first_win_pct":round(bf_win/total*100,2) if total>0 else 0,
                     "chase_win_pct":round((total-bf_win)/total*100,2) if total>0 else 0,
                     "formats":", ".join(sorted(grp["format"].unique())),
                     "avg_first_innings":round(grp.get("team1_score",
                                                pd.Series([0]*total)).mean(),1),
                     "avg_second_innings":round(grp.get("team2_score",
                                                 pd.Series([0]*total)).mean(),1),
                     "highest_score":int(grp.get("team1_score",
                                          pd.Series([0]*total)).max()),
                     "lowest_score":int(grp.get("team1_score",
                                         pd.Series([999]*total)).min()),
                     })
    return pd.DataFrame(rows).sort_values("matches_played", ascending=False).reset_index(drop=True)


def build_tournament_stats(matches):
    teams = pd.unique(matches[["team1","team2"]].values.ravel())
    rows = []
    for t in teams:
        sub = matches[(matches["team1"]==t)|(matches["team2"]==t)]
        for tourn, grp in sub.groupby("tournament"):
            wins  = len(grp[grp["winner"]==t])
            total = len(grp)
            rows.append({"team":t,"tournament":tourn,
                          "format":grp["format"].iloc[0],
                          "matches":total,"wins":wins,
                          "losses":total-wins,
                          "win_pct":round(wins/total*100,2) if total>0 else 0})
    return pd.DataFrame(rows)


# ==============================================================================
#  MAIN PIPELINE
# ==============================================================================

def run_real_pipeline():
    print("=" * 65, flush=True)
    print("  REAL DATA PREPROCESSING PIPELINE", flush=True)
    print("=" * 65, flush=True)

    # -- Task 2: IPL ---------------------------------------------------------
    ipl_matches    = process_ipl_matches()
    ipl_deliveries = process_ipl_deliveries()
    ipl_ps         = build_player_stats_from_deliveries(ipl_deliveries, ipl_matches)

    # -- Task 3: ODI ---------------------------------------------------------
    odi_matches, odi_ps = process_odi_data()

    # -- Combine cricket -----------------------------------------------------
    print("\n=== COMBINING IPL + ODI ===", flush=True)

    # Shared match columns
    match_cols = ["match_id","season","year","month","month_name","date","venue","city",
                  "format","tournament","stage","team1","team2","toss_winner","toss_decision",
                  "toss_match_win","toss_field_first","batting_first_team","batting_first_won",
                  "winner","result","win_by_runs","win_by_wickets","is_no_result",
                  "target_runs","player_of_match"]

    ipl_s = ipl_matches[[c for c in match_cols if c in ipl_matches.columns]].copy()
    odi_s = odi_matches[[c for c in match_cols if c in odi_matches.columns]].copy()
    for c in ipl_s.columns:
        if c not in odi_s.columns: odi_s[c] = np.nan
    for c in odi_s.columns:
        if c not in ipl_s.columns: ipl_s[c] = np.nan
    all_matches = pd.concat([ipl_s, odi_s], ignore_index=True)
    all_matches.sort_values("date", inplace=True)
    all_matches.reset_index(drop=True, inplace=True)
    _l("cricket_combined", "Concat",
       f"IPL ({len(ipl_s):,}) + ODI ({len(odi_s):,}) matches",
       len(ipl_s)+len(odi_s), len(all_matches))

    # Shared player-stat columns
    ps_cols = ["match_id","season","year","tournament","format","date","venue",
               "player","team","opponent","role","player_won",
               "bat_runs","bat_balls","bat_fours","bat_sixes","bat_strike_rate",
               "is_dismissed","is_fifty","is_hundred","is_duck",
               "bowl_overs","bowl_balls","bowl_runs","bowl_wickets",
               "bowl_economy","bowl_dots","is_four_wicket","is_five_wicket"]

    ipl_ps_s = ipl_ps[[c for c in ps_cols if c in ipl_ps.columns]].copy()
    odi_ps_s = odi_ps[[c for c in ps_cols if c in odi_ps.columns]].copy()
    for c in ipl_ps_s.columns:
        if c not in odi_ps_s.columns: odi_ps_s[c] = np.nan
    for c in odi_ps_s.columns:
        if c not in ipl_ps_s.columns: ipl_ps_s[c] = np.nan
    all_ps = pd.concat([ipl_ps_s, odi_ps_s], ignore_index=True)
    all_ps.sort_values(["player","date"], inplace=True)
    all_ps.reset_index(drop=True, inplace=True)
    _l("player_stats", "Concat",
       f"IPL ({len(ipl_ps_s):,}) + ODI ({len(odi_ps_s):,}) player stats",
       len(ipl_ps_s)+len(odi_ps_s), len(all_ps))

    player_agg  = build_player_agg(all_ps)
    team_stats  = build_team_stats(all_matches)
    team_yr     = build_team_year_stats(all_matches)
    venue_stats = build_venue_stats(all_matches)
    tourn_stats = build_tournament_stats(all_matches)

    # -- Task 4: EPL ---------------------------------------------------------
    epl         = process_epl_matches()
    epl_ts      = build_epl_team_stats(epl)
    epl_ty      = build_epl_team_year(epl)

    # -- Save ----------------------------------------------------------------
    print("\n=== SAVING TO data/processed/ ===", flush=True)
    saves = {
        "cricket_matches.csv":      all_matches,
        "player_stats.csv":         all_ps,
        "player_agg.csv":           player_agg,
        "team_stats.csv":           team_stats,
        "team_year_stats.csv":      team_yr,
        "venue_stats.csv":          venue_stats,
        "tournament_stats.csv":     tourn_stats,
        "football_matches.csv":     epl,
        "football_team_stats.csv":  epl_ts,
        "football_team_year.csv":   epl_ty,
    }
    for fname, df in saves.items():
        df.to_csv(pp(fname), index=False)
        print(f"  Saved {fname:<45} {len(df):>8,} rows x {df.shape[1]:>3} cols", flush=True)

    # Save log
    pd.DataFrame(_log).to_csv(pp("preprocessing_log.csv"), index=False)
    print(f"\n  Preprocessing log: {len(_log)} steps", flush=True)

    # Summary
    total = sum(len(d) for d in saves.values())
    print(f"\n  Total processed records: {total:,}", flush=True)
    print("=" * 65, flush=True)
    print("  REAL DATA PIPELINE COMPLETE", flush=True)
    print("=" * 65, flush=True)
    return saves


if __name__ == "__main__":
    run_real_pipeline()
