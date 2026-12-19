"""
Centralised data loader with caching.
All pages import from here so data is loaded once per session.
"""
import os
import pandas as pd
import streamlit as st

PROC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data", "processed")

def _path(name: str) -> str:
    return os.path.join(PROC_DIR, name)

@st.cache_data(show_spinner=False)
def load_cricket_matches() -> pd.DataFrame:
    from utils.column_compat import ensure_cricket_score_cols
    df = pd.read_csv(_path("cricket_matches.csv"), parse_dates=["date"])
    return ensure_cricket_score_cols(df)

@st.cache_data(show_spinner=False)
def load_player_stats() -> pd.DataFrame:
    df = pd.read_csv(_path("player_stats.csv"), parse_dates=["date"])
    return df

@st.cache_data(show_spinner=False)
def load_team_stats() -> pd.DataFrame:
    from utils.column_compat import ensure_team_stats_cols
    return ensure_team_stats_cols(pd.read_csv(_path("team_stats.csv")))

@st.cache_data(show_spinner=False)
def load_team_year_stats() -> pd.DataFrame:
    return pd.read_csv(_path("team_year_stats.csv"))

@st.cache_data(show_spinner=False)
def load_player_agg() -> pd.DataFrame:
    from utils.column_compat import ensure_player_agg_cols
    return ensure_player_agg_cols(pd.read_csv(_path("player_agg.csv")))

@st.cache_data(show_spinner=False)
def load_venue_stats() -> pd.DataFrame:
    return pd.read_csv(_path("venue_stats.csv"))

@st.cache_data(show_spinner=False)
def load_tournament_stats() -> pd.DataFrame:
    return pd.read_csv(_path("tournament_stats.csv"))

@st.cache_data(show_spinner=False)
def load_badminton() -> pd.DataFrame:
    return pd.read_csv(_path("badminton_results.csv"))

@st.cache_data(show_spinner=False)
def load_badminton_player_agg() -> pd.DataFrame:
    return pd.read_csv(_path("badminton_player_agg.csv"))

@st.cache_data(show_spinner=False)
def load_badminton_year_stats() -> pd.DataFrame:
    return pd.read_csv(_path("badminton_year_stats.csv"))

@st.cache_data(show_spinner=False)
def load_badminton_tournament_stats() -> pd.DataFrame:
    return pd.read_csv(_path("badminton_tournament_stats.csv"))

@st.cache_data(show_spinner=False)
def load_preprocessing_log() -> pd.DataFrame:
    return pd.read_csv(_path("preprocessing_log.csv"))

# ── Football ──────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_football_matches() -> pd.DataFrame:
    return pd.read_csv(_path("football_matches.csv"), parse_dates=["date"])

@st.cache_data(show_spinner=False)
def load_football_player_stats() -> pd.DataFrame:
    return pd.read_csv(_path("football_player_stats.csv"), parse_dates=["date"])

@st.cache_data(show_spinner=False)
def load_football_team_stats() -> pd.DataFrame:
    return pd.read_csv(_path("football_team_stats.csv"))

@st.cache_data(show_spinner=False)
def load_football_team_year() -> pd.DataFrame:
    return pd.read_csv(_path("football_team_year.csv"))

@st.cache_data(show_spinner=False)
def load_football_player_agg() -> pd.DataFrame:
    return pd.read_csv(_path("football_player_agg.csv"))

# ── Tennis ────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_tennis_results() -> pd.DataFrame:
    return pd.read_csv(_path("tennis_results.csv"))

@st.cache_data(show_spinner=False)
def load_tennis_player_agg() -> pd.DataFrame:
    return pd.read_csv(_path("tennis_player_agg.csv"))

@st.cache_data(show_spinner=False)
def load_tennis_year_stats() -> pd.DataFrame:
    return pd.read_csv(_path("tennis_year_stats.csv"))

@st.cache_data(show_spinner=False)
def load_tennis_slam_stats() -> pd.DataFrame:
    return pd.read_csv(_path("tennis_slam_stats.csv"))
