"""
Data Preprocessing and Wrangling Pipeline
==========================================
Demonstrates all required DAV project preprocessing steps:
  1. Data Loading
  2. Data Cleaning  (missing values, duplicates, and type correction)
  3. Data Wrangling (filtering, grouping, aggregation, merging, feature engineering)
  4. Derived columns and performance metrics
  5. Saving processed datasets
"""

import pandas as pd
import numpy as np
import os
import warnings
from utils.data_validation import ensure_range

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR  = os.path.join(BASE_DIR, "data", "raw")
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROC_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PREPROCESSING LOG  –  tracks every step for academic demonstration
# ══════════════════════════════════════════════════════════════════════════════
preprocessing_log: list[dict] = []

def log_step(dataset: str, step: str, description: str, before=None, after=None):
    entry = {
        "dataset":     dataset,
        "step":        step,
        "description": description,
        "records_before": before,
        "records_after":  after,
        "records_removed": (before - after) if (before is not None and after is not None) else None,
    }
    preprocessing_log.append(entry)
    removed = f"  |  removed {before - after}" if (before is not None and after is not None) else ""
    print(f"  [{dataset}] {step}: {description}{removed}")


def get_preprocessing_log() -> pd.DataFrame:
    return pd.DataFrame(preprocessing_log)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 – CRICKET MATCH DATA
# ══════════════════════════════════════════════════════════════════════════════

def load_and_clean_cricket_matches() -> pd.DataFrame:
    """Load, clean, and wrangle the combined cricket match dataset."""
    print("\n═══ CRICKET MATCHES — Preprocessing ═══")

    # ── 1.1 Load ──────────────────────────────────────────────────────────────
    df = pd.read_csv(os.path.join(RAW_DIR, "all_cricket_matches.csv"))
    log_step("cricket_matches", "Load", f"Loaded raw CSV", before=len(df), after=len(df))

    # ── 1.2 Data Types ────────────────────────────────────────────────────────
    df["date"]         = pd.to_datetime(df["date"], errors="coerce")
    df["season"]       = df["season"].astype(int)
    df["team1_score"]  = pd.to_numeric(df["team1_score"], errors="coerce")
    df["team2_score"]  = pd.to_numeric(df["team2_score"], errors="coerce")
    df["team1_wickets"]= pd.to_numeric(df["team1_wickets"], errors="coerce")
    df["team2_wickets"]= pd.to_numeric(df["team2_wickets"], errors="coerce")
    log_step("cricket_matches", "Type Correction", "Parsed dates, cast numeric columns")

    # ── 1.3 Missing Values ────────────────────────────────────────────────────
    n_before = len(df)
    missing_summary = df.isnull().sum()
    # Drop rows where critical fields are missing
    df.dropna(subset=["team1", "team2", "winner", "team1_score", "team2_score", "date"], inplace=True)
    # Fill non-critical missing values
    df["city"].fillna("Unknown", inplace=True)
    df["player_of_match"].fillna("Unknown", inplace=True)
    log_step("cricket_matches", "Missing Values", "Dropped rows with critical NaNs; filled non-critical", before=n_before, after=len(df))

    # ── 1.4 Duplicates ────────────────────────────────────────────────────────
    n_before = len(df)
    df.drop_duplicates(subset=["match_id"], inplace=True)
    log_step("cricket_matches", "Duplicates", "Removed duplicate match_ids", before=n_before, after=len(df))

    for column in ["team1_score", "team2_score"]:
        ensure_range(df, column, minimum=0)
    for column in ["team1_wickets", "team2_wickets"]:
        ensure_range(df, column, minimum=0, maximum=10)

    # ── 1.6 Feature Engineering ───────────────────────────────────────────────
    df["year"]         = df["date"].dt.year
    df["month"]        = df["date"].dt.month
    df["month_name"]   = df["date"].dt.strftime("%b")
    df["run_diff"]     = df["team1_score"] - df["team2_score"]
    df["total_runs"]   = df["team1_score"] + df["team2_score"]
    df["is_high_score"]= (df["team1_score"] >= 180).astype(int)   # T20 flag

    # Toss advantage: did toss winner also win the match?
    df["toss_match_win"] = (df["toss_winner"] == df["winner"]).astype(int)

    # Batting-first vs chasing result
    df["batting_first_team"] = df.apply(
        lambda r: r["team1"] if r["toss_decision"] == "bat" else r["team2"], axis=1
    )
    df["batting_first_won"] = (df["batting_first_team"] == df["winner"]).astype(int)

    # Format-based run rate
    df["team1_run_rate"] = np.where(
        df["team1_overs"] > 0,
        df["team1_score"] / df["team1_overs"],
        0.0
    ).round(2)
    df["team2_run_rate"] = np.where(
        df["team2_overs"] > 0,
        df["team2_score"] / df["team2_overs"],
        0.0
    ).round(2)

    log_step("cricket_matches", "Feature Engineering",
             "Added year/month, run_diff, toss_match_win, batting_first_won, run_rates")

    # ── 1.7 Sort & Reset ──────────────────────────────────────────────────────
    df.sort_values(["date"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"  → Final cricket matches dataset: {len(df)} records, {df.shape[1]} columns")
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 – CRICKET PLAYER STATS
# ══════════════════════════════════════════════════════════════════════════════

def load_and_clean_player_stats() -> pd.DataFrame:
    """Load and clean the combined cricket player stats (IPL + International)."""
    print("\n═══ CRICKET PLAYER STATS — Preprocessing ═══")

    # ── 2.1 Load & Merge both player datasets ────────────────────────────────
    ipl  = pd.read_csv(os.path.join(RAW_DIR, "ipl_player_stats.csv"))
    intl = pd.read_csv(os.path.join(RAW_DIR, "international_player_stats.csv"))
    df   = pd.concat([ipl, intl], ignore_index=True)
    log_step("player_stats", "Load & Merge", f"Merged IPL ({len(ipl)}) + International ({len(intl)}) player stats",
             before=len(ipl) + len(intl), after=len(df))

    # ── 2.2 Data Types ────────────────────────────────────────────────────────
    df["date"]         = pd.to_datetime(df["date"], errors="coerce")
    df["season"]       = pd.to_numeric(df["season"], errors="coerce").astype("Int64")
    numeric_cols = ["bat_runs","bat_balls","bat_fours","bat_sixes",
                    "bowl_overs","bowl_wickets","bowl_runs","bowl_maidens"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    log_step("player_stats", "Type Correction", "Cast numeric columns, filled NaN→0")

    # ── 2.3 Missing Values ────────────────────────────────────────────────────
    n_before = len(df)
    df.dropna(subset=["player", "team", "date", "format"], inplace=True)
    df["bat_dismissal"].fillna("not out", inplace=True)
    df["opponent"].fillna("Unknown", inplace=True)
    log_step("player_stats", "Missing Values", "Dropped rows missing player/team/date; filled dismissal",
             before=n_before, after=len(df))

    # ── 2.4 Duplicates ────────────────────────────────────────────────────────
    n_before = len(df)
    df.drop_duplicates(subset=["match_id", "player"], inplace=True)
    log_step("player_stats", "Duplicates", "Removed duplicate (match_id, player) rows",
             before=n_before, after=len(df))

    for column in ["bat_runs", "bat_balls", "bowl_runs"]:
        ensure_range(df, column, minimum=0)
    ensure_range(df, "bowl_wickets", minimum=0, maximum=10)

    # ── 2.6 Feature Engineering ───────────────────────────────────────────────
    df["year"]  = df["date"].dt.year
    df["month"] = df["date"].dt.month

    # Batting metrics
    df["bat_strike_rate"] = np.where(
        df["bat_balls"] > 0,
        (df["bat_runs"] / df["bat_balls"] * 100).round(2),
        0.0
    )
    df["is_fifty"]    = (df["bat_runs"] >= 50).astype(int)
    df["is_hundred"]  = (df["bat_runs"] >= 100).astype(int)
    df["is_duck"]     = ((df["bat_runs"] == 0) & (df["bat_dismissal"] != "not out")).astype(int)
    df["bat_boundary_runs"] = df["bat_fours"] * 4 + df["bat_sixes"] * 6

    # Bowling metrics
    df["bowl_economy"] = np.where(
        df["bowl_overs"] > 0,
        (df["bowl_runs"] / df["bowl_overs"]).round(2),
        0.0
    )
    df["bowl_avg"] = np.where(
        df["bowl_wickets"] > 0,
        (df["bowl_runs"] / df["bowl_wickets"]).round(2),
        np.nan
    )
    df["is_four_wicket"] = (df["bowl_wickets"] >= 4).astype(int)
    df["is_five_wicket"] = (df["bowl_wickets"] >= 5).astype(int)

    # All-round contribution score (simple composite)
    df["allround_score"] = (df["bat_runs"] / 10 + df["bowl_wickets"] * 5).round(2)

    log_step("player_stats", "Feature Engineering",
             "Added strike_rate, is_fifty/hundred/duck, bowl_economy, bowl_avg, allround_score")

    # ── 2.7 Sort & Reset ──────────────────────────────────────────────────────
    df.sort_values(["player", "date"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"  → Final player stats dataset: {len(df)} records, {df.shape[1]} columns")
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 – CRICKET AGGREGATIONS (Team & Player level)
# ══════════════════════════════════════════════════════════════════════════════

def build_team_stats(matches_df: pd.DataFrame) -> pd.DataFrame:
    """Build team-level aggregated statistics from match data."""
    print("\n═══ TEAM STATS — Aggregation & Wrangling ═══")

    records = []
    all_teams = pd.unique(matches_df[["team1", "team2"]].values.ravel())

    for team in all_teams:
        for fmt in ["T20", "ODI", "T20I", "ALL"]:
            if fmt == "ALL":
                tm = matches_df[(matches_df["team1"] == team) | (matches_df["team2"] == team)]
            else:
                tm = matches_df[
                    ((matches_df["team1"] == team) | (matches_df["team2"] == team)) &
                    (matches_df["format"] == fmt)
                ]
            if len(tm) == 0:
                continue

            wins   = len(tm[tm["winner"] == team])
            losses = len(tm[tm["winner"] != team])
            total  = len(tm)

            # Runs scored BY this team
            runs_as_t1 = tm[tm["team1"] == team]["team1_score"].sum()
            runs_as_t2 = tm[tm["team2"] == team]["team2_score"].sum()
            total_runs = runs_as_t1 + runs_as_t2

            # Highest / Lowest score
            scores = pd.concat([
                tm[tm["team1"] == team]["team1_score"],
                tm[tm["team2"] == team]["team2_score"]
            ])
            highest = int(scores.max()) if len(scores) > 0 else 0
            lowest  = int(scores.min()) if len(scores) > 0 else 0
            avg_score = round(scores.mean(), 1) if len(scores) > 0 else 0

            records.append({
                "team":         team,
                "format":       fmt,
                "matches":      total,
                "wins":         wins,
                "losses":       losses,
                "win_pct":      round(wins / total * 100, 2) if total > 0 else 0,
                "total_runs":   int(total_runs),
                "avg_score":    avg_score,
                "highest_score":highest,
                "lowest_score": lowest,
                "toss_wins":    len(tm[tm["toss_winner"] == team]),
            })

    df = pd.DataFrame(records)
    log_step("team_stats", "Aggregation", f"Built team stats: {len(df)} team-format combinations")
    return df


def build_team_year_stats(matches_df: pd.DataFrame) -> pd.DataFrame:
    """Year-wise team performance."""
    records = []
    all_teams = pd.unique(matches_df[["team1", "team2"]].values.ravel())

    for team in all_teams:
        tm = matches_df[(matches_df["team1"] == team) | (matches_df["team2"] == team)]
        for year, grp in tm.groupby("year"):
            wins  = len(grp[grp["winner"] == team])
            total = len(grp)
            records.append({
                "team":    team,
                "year":    year,
                "matches": total,
                "wins":    wins,
                "losses":  total - wins,
                "win_pct": round(wins / total * 100, 2) if total > 0 else 0,
            })

    return pd.DataFrame(records).sort_values(["team", "year"])


def build_player_agg(player_df: pd.DataFrame) -> pd.DataFrame:
    """Build aggregated per-player career statistics."""
    print("\n═══ PLAYER AGGREGATIONS — Wrangling ═══")

    agg = player_df.groupby(["player", "team", "role", "format"]).agg(
        matches        = ("match_id", "nunique"),
        innings        = ("bat_runs", "count"),
        total_runs     = ("bat_runs", "sum"),
        highest_score  = ("bat_runs", "max"),
        fifties        = ("is_fifty", "sum"),
        hundreds       = ("is_hundred", "sum"),
        ducks          = ("is_duck", "sum"),
        total_balls    = ("bat_balls", "sum"),
        total_fours    = ("bat_fours", "sum"),
        total_sixes    = ("bat_sixes", "sum"),
        total_wickets  = ("bowl_wickets", "sum"),
        total_bowl_runs= ("bowl_runs", "sum"),
        total_overs    = ("bowl_overs", "sum"),
        four_wickets   = ("is_four_wicket", "sum"),
        five_wickets   = ("is_five_wicket", "sum"),
        matches_won    = ("player_won", "sum"),
    ).reset_index()

    # Derived aggregated metrics
    agg["bat_avg"]   = np.where(
        agg["innings"] > 0,
        (agg["total_runs"] / agg["innings"]).round(2),
        0.0
    )
    agg["bat_sr"]    = np.where(
        agg["total_balls"] > 0,
        (agg["total_runs"] / agg["total_balls"] * 100).round(2),
        0.0
    )
    agg["bowl_avg"]  = np.where(
        agg["total_wickets"] > 0,
        (agg["total_bowl_runs"] / agg["total_wickets"]).round(2),
        np.nan
    )
    agg["bowl_economy"] = np.where(
        agg["total_overs"] > 0,
        (agg["total_bowl_runs"] / agg["total_overs"]).round(2),
        np.nan
    )
    agg["win_pct"] = np.where(
        agg["matches"] > 0,
        (agg["matches_won"] / agg["matches"] * 100).round(2),
        0.0
    )

    log_step("player_agg", "Aggregation", f"Built player career aggregates: {len(agg)} rows")
    return agg


def build_venue_stats(matches_df: pd.DataFrame) -> pd.DataFrame:
    """Venue-level analytics."""
    print("\n═══ VENUE STATS — Aggregation ═══")
    records = []

    for venue, grp in matches_df.groupby("venue"):
        total = len(grp)
        bf_won = grp["batting_first_won"].sum()
        avg_t1 = grp["team1_score"].mean()
        avg_t2 = grp["team2_score"].mean()
        high   = grp[["team1_score","team2_score"]].max().max()
        low    = grp[["team1_score","team2_score"]].min().min()

        records.append({
            "venue":              venue,
            "city":               grp["city"].iloc[0],
            "matches_played":     total,
            "avg_first_innings":  round(avg_t1, 1),
            "avg_second_innings": round(avg_t2, 1),
            "highest_score":      int(high),
            "lowest_score":       int(low),
            "bat_first_wins":     int(bf_won),
            "chase_wins":         int(total - bf_won),
            "bat_first_win_pct":  round(bf_won / total * 100, 2) if total > 0 else 0,
            "chase_win_pct":      round((total - bf_won) / total * 100, 2) if total > 0 else 0,
            "formats":            ", ".join(sorted(grp["format"].unique())),
        })

    df = pd.DataFrame(records).sort_values("matches_played", ascending=False)
    log_step("venue_stats", "Aggregation", f"Built venue stats: {len(df)} venues")
    return df


def build_tournament_stats(matches_df: pd.DataFrame) -> pd.DataFrame:
    """Tournament-level team performance."""
    records = []
    all_teams = pd.unique(matches_df[["team1","team2"]].values.ravel())

    for team in all_teams:
        tm = matches_df[(matches_df["team1"] == team) | (matches_df["team2"] == team)]
        for tourn, grp in tm.groupby("tournament"):
            wins  = len(grp[grp["winner"] == team])
            total = len(grp)
            records.append({
                "team":       team,
                "tournament": tourn,
                "matches":    total,
                "wins":       wins,
                "losses":     total - wins,
                "win_pct":    round(wins / total * 100, 2) if total > 0 else 0,
                "format":     grp["format"].iloc[0],
            })

    return pd.DataFrame(records)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 – BADMINTON DATA
# ══════════════════════════════════════════════════════════════════════════════

def load_and_clean_badminton() -> pd.DataFrame:
    """Load, clean, and wrangle the badminton dataset."""
    print("\n═══ BADMINTON — Preprocessing ═══")

    df = pd.read_csv(os.path.join(RAW_DIR, "badminton_results.csv"))
    log_step("badminton", "Load", f"Loaded raw CSV", before=len(df), after=len(df))

    # ── Type Correction ───────────────────────────────────────────────────────
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    int_cols = ["match_wins","match_losses","total_matches","sets_won","sets_lost",
                "is_gold","is_silver","is_bronze","is_medal","is_title",
                "tournament_prestige","is_team_event"]
    for col in int_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    log_step("badminton", "Type Correction", "Cast numeric columns to int")

    # ── Missing Values ────────────────────────────────────────────────────────
    n_before = len(df)
    df.dropna(subset=["player","year","tournament","category"], inplace=True)
    df["country"].fillna("Unknown", inplace=True)
    df["result"].fillna("R64", inplace=True)
    log_step("badminton", "Missing Values", "Dropped rows with critical NaNs",
             before=n_before, after=len(df))

    # ── Duplicates ────────────────────────────────────────────────────────────
    n_before = len(df)
    df.drop_duplicates(subset=["player","year","tournament"], inplace=True)
    log_step("badminton", "Duplicates", "Removed duplicate (player,year,tournament) entries",
             before=n_before, after=len(df))

    for column in ["match_wins", "match_losses", "total_matches"]:
        ensure_range(df, column, minimum=0)
    if (df["match_wins"] > df["total_matches"]).any() or (
        df["match_losses"] > df["total_matches"]
    ).any():
        raise ValueError("Badminton wins and losses cannot exceed total_matches.")

    # ── Feature Engineering ───────────────────────────────────────────────────
    df["win_rate"] = np.where(
        df["total_matches"] > 0,
        (df["match_wins"] / df["total_matches"] * 100).round(2),
        0.0
    )
    df["is_finalist"]     = (df["round_reached"].isin(["F"])).astype(int)
    df["is_semifinalist"] = (df["round_reached"].isin(["SF","F"])).astype(int)
    df["decade"]          = (df["year"] // 5 * 5).astype(int)

    log_step("badminton", "Feature Engineering",
             "Added win_rate, is_finalist, is_semifinalist, decade")

    df.sort_values(["player","year","tournament"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"  → Final badminton dataset: {len(df)} records, {df.shape[1]} columns")
    return df


def build_badminton_player_agg(badminton_df: pd.DataFrame) -> pd.DataFrame:
    """Career aggregations per player."""
    agg = badminton_df.groupby(["player","country","category"]).agg(
        tournaments_entered = ("tournament", "nunique"),
        years_active        = ("year", "nunique"),
        total_matches       = ("total_matches", "sum"),
        match_wins          = ("match_wins", "sum"),
        match_losses        = ("match_losses", "sum"),
        titles              = ("is_title", "sum"),
        golds               = ("is_gold", "sum"),
        silvers             = ("is_silver", "sum"),
        bronzes             = ("is_bronze", "sum"),
        medals              = ("is_medal", "sum"),
        finals_reached      = ("is_finalist", "sum"),
        semis_reached       = ("is_semifinalist", "sum"),
        first_year          = ("year", "min"),
        last_year           = ("year", "max"),
    ).reset_index()

    agg["career_win_pct"] = np.where(
        agg["total_matches"] > 0,
        (agg["match_wins"] / agg["total_matches"] * 100).round(2),
        0.0
    )
    agg["career_span"] = agg["last_year"] - agg["first_year"] + 1

    return agg


def build_badminton_year_stats(badminton_df: pd.DataFrame) -> pd.DataFrame:
    """Year-wise performance per player."""
    agg = badminton_df.groupby(["player","country","category","year"]).agg(
        tournaments = ("tournament", "nunique"),
        matches     = ("total_matches", "sum"),
        wins        = ("match_wins", "sum"),
        titles      = ("is_title", "sum"),
        medals      = ("is_medal", "sum"),
        golds       = ("is_gold", "sum"),
        silvers     = ("is_silver", "sum"),
        bronzes     = ("is_bronze", "sum"),
    ).reset_index()
    agg["win_pct"] = np.where(
        agg["matches"] > 0,
        (agg["wins"] / agg["matches"] * 100).round(2),
        0.0
    )
    return agg.sort_values(["player","year"])


def build_badminton_tournament_stats(badminton_df: pd.DataFrame) -> pd.DataFrame:
    """Tournament-level statistics."""
    agg = badminton_df.groupby(["tournament","category"]).agg(
        players_entered = ("player", "nunique"),
        editions        = ("year", "nunique"),
        total_matches   = ("total_matches", "sum"),
        golds           = ("is_gold", "sum"),
        silvers         = ("is_silver", "sum"),
        bronzes         = ("is_bronze", "sum"),
        prestige        = ("tournament_prestige", "first"),
    ).reset_index()
    return agg.sort_values("prestige", ascending=False)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE – Run everything, save processed files
# ══════════════════════════════════════════════════════════════════════════════

def run_full_pipeline() -> dict:
    """
    Execute the full preprocessing pipeline.
    Returns a dict of all processed DataFrames.
    """
    print("=" * 60)
    print("  SPORTS ANALYTICS — DATA PREPROCESSING PIPELINE")
    print("=" * 60)

    # Cricket
    cricket_matches    = load_and_clean_cricket_matches()
    player_stats       = load_and_clean_player_stats()
    team_stats         = build_team_stats(cricket_matches)
    team_year_stats    = build_team_year_stats(cricket_matches)
    player_agg         = build_player_agg(player_stats)
    venue_stats        = build_venue_stats(cricket_matches)
    tournament_stats   = build_tournament_stats(cricket_matches)

    # Badminton
    badminton          = load_and_clean_badminton()
    badminton_player   = build_badminton_player_agg(badminton)
    badminton_year     = build_badminton_year_stats(badminton)
    badminton_tourn    = build_badminton_tournament_stats(badminton)

    # ── Save processed files ─────────────────────────────────────────────────
    saves = {
        "cricket_matches.csv":          cricket_matches,
        "player_stats.csv":             player_stats,
        "team_stats.csv":               team_stats,
        "team_year_stats.csv":          team_year_stats,
        "player_agg.csv":               player_agg,
        "venue_stats.csv":              venue_stats,
        "tournament_stats.csv":         tournament_stats,
        "badminton_results.csv":        badminton,
        "badminton_player_agg.csv":     badminton_player,
        "badminton_year_stats.csv":     badminton_year,
        "badminton_tournament_stats.csv": badminton_tourn,
    }

    for filename, df in saves.items():
        path = os.path.join(PROC_DIR, filename)
        df.to_csv(path, index=False)

    # Save preprocessing log
    log_df = get_preprocessing_log()
    log_df.to_csv(os.path.join(PROC_DIR, "preprocessing_log.csv"), index=False)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Files saved to: {PROC_DIR}")
    for filename, df in saves.items():
        print(f"    {filename:45s}  {len(df):>6,} rows  ×  {df.shape[1]:>3} cols")
    print(f"\n  Preprocessing log: {len(log_df)} steps recorded")

    return {
        "cricket_matches":   cricket_matches,
        "player_stats":      player_stats,
        "team_stats":        team_stats,
        "team_year_stats":   team_year_stats,
        "player_agg":        player_agg,
        "venue_stats":       venue_stats,
        "tournament_stats":  tournament_stats,
        "badminton":         badminton,
        "badminton_player":  badminton_player,
        "badminton_year":    badminton_year,
        "badminton_tourn":   badminton_tourn,
        "log":               log_df,
    }


if __name__ == "__main__":
    run_full_pipeline()
