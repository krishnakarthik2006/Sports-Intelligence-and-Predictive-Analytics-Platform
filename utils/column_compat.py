"""
Column compatibility helpers.
Guards every page against columns that may be absent in the real dataset
(team1_score, team2_score, avg_score, highest_score, run_diff, etc.)
"""

import pandas as pd
import numpy as np


def ensure_cricket_score_cols(matches: pd.DataFrame) -> pd.DataFrame:
    """
    If cricket_matches is missing team1_score / team2_score (real data),
    fill them with NaN so all downstream code can guard with has_col().
    Also re-derives run_diff, batting_first_won if missing.
    """
    df = matches.copy()

    # Score columns - fill with NaN if absent
    for col in ["team1_score", "team2_score", "team1_wickets", "team2_wickets",
                "team1_run_rate", "team2_run_rate", "run_diff",
                "avg_score", "highest_score", "lowest_score"]:
        if col not in df.columns:
            df[col] = np.nan

    # batting_first_won - needed for toss analysis
    if "batting_first_won" not in df.columns:
        if "batting_first_team" in df.columns and "winner" in df.columns:
            df["batting_first_won"] = (df["batting_first_team"] == df["winner"]).astype(int)
        else:
            df["batting_first_won"] = 0

    # batting_first_team
    if "batting_first_team" not in df.columns:
        if "toss_decision" in df.columns and "toss_winner" in df.columns:
            df["batting_first_team"] = np.where(
                df["toss_decision"] == "bat",
                df["toss_winner"],
                np.where(df["toss_winner"] == df["team1"], df["team2"], df["team1"])
            )
        else:
            df["batting_first_team"] = df["team1"]

    # toss_match_win
    if "toss_match_win" not in df.columns:
        df["toss_match_win"] = (df["toss_winner"] == df["winner"]).astype(int) \
                               if "toss_winner" in df.columns else 0

    # result (win_by_runs / win_by_wickets)
    for col in ["win_by_runs", "win_by_wickets", "result", "is_no_result"]:
        if col not in df.columns:
            df[col] = 0 if col in ["win_by_runs","win_by_wickets","is_no_result"] else "Unknown"

    # city
    if "city" not in df.columns and "venue" in df.columns:
        df["city"] = df["venue"].str.split(",").str[-1].str.strip()

    return df


def ensure_team_stats_cols(team_stats: pd.DataFrame) -> pd.DataFrame:
    """Add missing columns to team_stats with safe defaults."""
    df = team_stats.copy()
    defaults = {
        "avg_score":       0.0,
        "highest_score":   0,
        "lowest_score":    0,
        "total_runs":      0,
        "draws":           0,
        "clean_sheets":    0,
    }
    for col, default in defaults.items():
        if col not in df.columns:
            df[col] = default
    return df


def ensure_player_agg_cols(player_agg: pd.DataFrame) -> pd.DataFrame:
    """Add missing columns to player_agg with safe defaults."""
    df = player_agg.copy()
    defaults = {
        "total_runs":      0,
        "total_balls":     0,
        "total_fours":     0,
        "total_sixes":     0,
        "bat_avg":         0.0,
        "bat_sr":          0.0,
        "highest_score":   0,
        "fifties":         0,
        "hundreds":        0,
        "ducks":           0,
        "total_wickets":   0,
        "total_bowl_runs": 0,
        "total_overs":     0.0,
        "bowl_avg":        np.nan,
        "bowl_economy":    np.nan,
        "four_wickets":    0,
        "five_wickets":    0,
        "win_pct":         0.0,
        "matches_won":     0,
    }
    for col, default in defaults.items():
        if col not in df.columns:
            df[col] = default
    return df


def has_col(df: pd.DataFrame, col: str) -> bool:
    """True if column exists AND has at least one non-null value."""
    return col in df.columns and df[col].notna().any()


def safe_val(series_row, col, default=0):
    """Safely get a column from a pandas Series row."""
    try:
        v = series_row[col]
        return default if (pd.isna(v) if not isinstance(v, str) else False) else v
    except (KeyError, TypeError):
        return default


import math as _math

def safe_int(val, default=0):
    """Convert val to int safely — returns default for NaN, None, or unconvertible values."""
    try:
        if val is None:
            return default
        if isinstance(val, float) and _math.isnan(val):
            return default
        return int(val)
    except (ValueError, TypeError):
        return default
