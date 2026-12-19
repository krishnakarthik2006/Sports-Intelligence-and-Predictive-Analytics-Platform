"""
Football & Tennis Preprocessing Pipeline
Cleans raw CSVs, engineers features, builds aggregations, saves to processed/.
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")
from utils.data_validation import ensure_range

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR  = os.path.join(BASE_DIR, "data", "raw")
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROC_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
#  FOOTBALL MATCHES
# ══════════════════════════════════════════════════════════════════════════════

def process_football_matches() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(RAW_DIR, "football_matches.csv"))
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["season"] = pd.to_numeric(df["season"], errors="coerce").astype("Int64")

    num_cols = ["home_goals","away_goals","total_goals","home_shots","away_shots",
                "home_possession","home_yellow_cards","away_yellow_cards",
                "home_red_cards","away_red_cards"]
    for c in num_cols:
        values = pd.to_numeric(df[c], errors="coerce")
        df[c] = values if c in ["home_goals", "away_goals"] else values.fillna(0).astype(int)

    df.dropna(subset=["home_team","away_team","date","result"], inplace=True)
    df.drop_duplicates(subset=["match_id"], inplace=True)
    df.dropna(subset=["home_goals", "away_goals"], inplace=True)
    ensure_range(df, "home_goals", minimum=0)
    ensure_range(df, "away_goals", minimum=0)
    ensure_range(df, "home_possession", minimum=0, maximum=100)
    df["home_goals"] = df["home_goals"].astype(int)
    df["away_goals"] = df["away_goals"].astype(int)

    # Feature engineering
    df["year"]             = df["date"].dt.year
    df["month"]            = df["date"].dt.month
    df["goal_diff"]        = df["home_goals"] - df["away_goals"]
    df["is_draw"]          = (df["result"] == "Draw").astype(int)
    df["home_win"]         = (df["result"] == "Home Win").astype(int)
    df["away_win"]         = (df["result"] == "Away Win").astype(int)
    df["total_cards"]      = (df["home_yellow_cards"] + df["away_yellow_cards"] +
                              df["home_red_cards"] + df["away_red_cards"])
    df["high_scoring"]     = (df["total_goals"] >= 4).astype(int)
    df["clean_sheet_home"] = (df["away_goals"] == 0).astype(int)
    df["clean_sheet_away"] = (df["home_goals"] == 0).astype(int)

    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    df.to_csv(os.path.join(PROC_DIR, "football_matches.csv"), index=False)
    print(f"  Football matches  : {len(df):,} rows × {df.shape[1]} cols")
    return df


def process_football_players() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(RAW_DIR, "football_player_stats.csv"))
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["season"] = pd.to_numeric(df["season"], errors="coerce").astype("Int64")

    num_cols = ["goals","assists","shots","shots_on_target",
                "minutes_played","yellow_cards","red_cards"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    for column in ["goals", "assists", "shots", "shots_on_target", "minutes_played"]:
        ensure_range(df, column, minimum=0)

    df.dropna(subset=["player","team","date"], inplace=True)
    df.drop_duplicates(subset=["match_id","player"], inplace=True)
    if (df["shots_on_target"] > df["shots"]).any():
        raise ValueError("Football shots_on_target cannot exceed total shots.")

    df["year"]             = df["date"].dt.year
    df["goal_contribution"]= df["goals"] + df["assists"]
    df["shot_accuracy"]    = np.where(df["shots"] > 0,
                                      (df["shots_on_target"] / df["shots"] * 100).round(1),
                                      0.0)
    df["is_goal_scorer"]   = (df["goals"] > 0).astype(int)
    df["is_assister"]      = (df["assists"] > 0).astype(int)
    df["booked"]           = (df["yellow_cards"] + df["red_cards"] > 0).astype(int)
    df["mins_per_goal"]    = np.where(df["goals"] > 0,
                                      (df["minutes_played"] / df["goals"]).round(1),
                                      np.nan)

    df.sort_values(["player","date"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    df.to_csv(os.path.join(PROC_DIR, "football_player_stats.csv"), index=False)
    print(f"  Football players  : {len(df):,} rows × {df.shape[1]} cols")
    return df


def build_football_team_stats(matches_df: pd.DataFrame) -> pd.DataFrame:
    all_teams = pd.unique(matches_df[["home_team","away_team"]].values.ravel())
    records = []
    for team in all_teams:
        for comp in list(matches_df["competition"].unique()) + ["ALL"]:
            if comp == "ALL":
                sub = matches_df[(matches_df["home_team"]==team)|(matches_df["away_team"]==team)]
            else:
                sub = matches_df[
                    ((matches_df["home_team"]==team)|(matches_df["away_team"]==team)) &
                    (matches_df["competition"]==comp)
                ]
            if len(sub) == 0: continue
            wins  = len(sub[sub["winner"]==team])
            draws = len(sub[sub["result"]=="Draw"])
            losses= len(sub) - wins - draws
            gf_h  = sub[sub["home_team"]==team]["home_goals"].sum()
            gf_a  = sub[sub["away_team"]==team]["away_goals"].sum()
            ga_h  = sub[sub["home_team"]==team]["away_goals"].sum()
            ga_a  = sub[sub["away_team"]==team]["home_goals"].sum()
            gf = int(gf_h + gf_a); ga = int(ga_h + ga_a)
            total = len(sub)
            cs_h  = int(sub[sub["home_team"]==team]["clean_sheet_home"].sum())
            cs_a  = int(sub[sub["away_team"]==team]["clean_sheet_away"].sum())
            records.append({
                "team": team, "competition": comp,
                "matches": total, "wins": wins, "draws": draws, "losses": losses,
                "win_pct":   round(wins/total*100,2) if total>0 else 0,
                "goals_for": gf, "goals_against": ga,
                "goal_diff": gf - ga,
                "goals_per_match": round(gf/total,2) if total>0 else 0,
                "clean_sheets": cs_h + cs_a,
                "points": wins*3 + draws,
            })
    df = pd.DataFrame(records)
    df.to_csv(os.path.join(PROC_DIR, "football_team_stats.csv"), index=False)
    print(f"  Football team stats: {len(df):,} rows")
    return df


def build_football_team_year(matches_df: pd.DataFrame) -> pd.DataFrame:
    all_teams = pd.unique(matches_df[["home_team","away_team"]].values.ravel())
    records = []
    for team in all_teams:
        sub = matches_df[(matches_df["home_team"]==team)|(matches_df["away_team"]==team)]
        for year, grp in sub.groupby("year"):
            wins  = len(grp[grp["winner"]==team])
            draws = len(grp[grp["result"]=="Draw"])
            total = len(grp)
            gf = int(grp[grp["home_team"]==team]["home_goals"].sum() +
                     grp[grp["away_team"]==team]["away_goals"].sum())
            ga = int(grp[grp["home_team"]==team]["away_goals"].sum() +
                     grp[grp["away_team"]==team]["home_goals"].sum())
            records.append({
                "team": team, "year": int(year),
                "matches": total, "wins": wins, "draws": draws,
                "losses": total-wins-draws,
                "win_pct": round(wins/total*100,2) if total>0 else 0,
                "goals_for": gf, "goals_against": ga,
                "points": wins*3+draws,
            })
    df = pd.DataFrame(records).sort_values(["team","year"])
    df.to_csv(os.path.join(PROC_DIR, "football_team_year.csv"), index=False)
    print(f"  Football team/year : {len(df):,} rows")
    return df


def build_football_player_agg(players_df: pd.DataFrame) -> pd.DataFrame:
    agg = players_df.groupby(["player","team","position"]).agg(
        matches          = ("match_id","nunique"),
        goals            = ("goals","sum"),
        assists          = ("assists","sum"),
        shots            = ("shots","sum"),
        shots_on_target  = ("shots_on_target","sum"),
        minutes_played   = ("minutes_played","sum"),
        yellow_cards     = ("yellow_cards","sum"),
        red_cards        = ("red_cards","sum"),
        goal_contributions=("goal_contribution","sum"),
        matches_won      = ("team_won","sum"),
    ).reset_index()
    agg["goals_per_match"]  = (agg["goals"]   / agg["matches"]).round(2)
    agg["assists_per_match"]= (agg["assists"]  / agg["matches"]).round(2)
    agg["shot_accuracy"]    = np.where(agg["shots"]>0,
                                       (agg["shots_on_target"]/agg["shots"]*100).round(1),0)
    agg["mins_per_goal"]    = np.where(agg["goals"]>0,
                                       (agg["minutes_played"]/agg["goals"]).round(1),np.nan)
    agg["win_pct"]          = (agg["matches_won"]/agg["matches"]*100).round(2)
    agg.to_csv(os.path.join(PROC_DIR, "football_player_agg.csv"), index=False)
    print(f"  Football player agg: {len(agg):,} rows")
    return agg


# ══════════════════════════════════════════════════════════════════════════════
#  TENNIS
# ══════════════════════════════════════════════════════════════════════════════

def process_tennis() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(RAW_DIR, "tennis_results.csv"))
    df["year"]    = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df["prestige"]= pd.to_numeric(df["prestige"], errors="coerce").fillna(2).astype(int)

    int_cols = ["is_grand_slam","is_winner","is_finalist","is_semifinalist",
                "matches_played","matches_won","matches_lost",
                "sets_won","sets_lost","aces","double_faults"]
    for c in int_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

    df.dropna(subset=["player","year","tournament","tour"], inplace=True)
    df.drop_duplicates(subset=["player","year","tournament"], inplace=True)

    df["win_rate"]  = np.where(df["matches_played"]>0,
                               (df["matches_won"]/df["matches_played"]*100).round(2), 0.0)
    df["ace_rate"]  = np.where(df["matches_played"]>0,
                               (df["aces"]/df["matches_played"]).round(1), 0.0)
    df["slam_title"]= (df["is_winner"] & df["is_grand_slam"]).astype(int)

    df.sort_values(["player","year","tournament"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    df.to_csv(os.path.join(PROC_DIR, "tennis_results.csv"), index=False)
    print(f"  Tennis results    : {len(df):,} rows × {df.shape[1]} cols")
    return df


def build_tennis_player_agg(tennis_df: pd.DataFrame) -> pd.DataFrame:
    agg = tennis_df.groupby(["player","country","tour"]).agg(
        tournaments       = ("tournament","nunique"),
        years_active      = ("year","nunique"),
        matches_played    = ("matches_played","sum"),
        matches_won       = ("matches_won","sum"),
        titles            = ("is_winner","sum"),
        finals            = ("is_finalist","sum"),
        semis             = ("is_semifinalist","sum"),
        slam_titles       = ("slam_title","sum"),
        slam_finals       = ("is_finalist","sum"),
        total_aces        = ("aces","sum"),
        total_dfs         = ("double_faults","sum"),
        first_year        = ("year","min"),
        last_year         = ("year","max"),
    ).reset_index()
    agg["career_win_pct"] = np.where(agg["matches_played"]>0,
                                     (agg["matches_won"]/agg["matches_played"]*100).round(2),0.0)
    agg["career_span"]    = agg["last_year"] - agg["first_year"] + 1
    agg["titles_per_year"]= (agg["titles"]/agg["years_active"].replace(0,1)).round(2)
    agg.to_csv(os.path.join(PROC_DIR, "tennis_player_agg.csv"), index=False)
    print(f"  Tennis player agg : {len(agg):,} rows")
    return agg


def build_tennis_year_stats(tennis_df: pd.DataFrame) -> pd.DataFrame:
    agg = tennis_df.groupby(["player","country","tour","year"]).agg(
        tournaments   = ("tournament","nunique"),
        matches       = ("matches_played","sum"),
        wins          = ("matches_won","sum"),
        titles        = ("is_winner","sum"),
        finals        = ("is_finalist","sum"),
        slam_titles   = ("slam_title","sum"),
        aces          = ("aces","sum"),
    ).reset_index()
    agg["win_pct"] = np.where(agg["matches"]>0,
                               (agg["wins"]/agg["matches"]*100).round(2), 0.0)
    agg.to_csv(os.path.join(PROC_DIR, "tennis_year_stats.csv"), index=False)
    print(f"  Tennis year stats : {len(agg):,} rows")
    return agg


def build_tennis_slam_stats(tennis_df: pd.DataFrame) -> pd.DataFrame:
    slams = ["Australian Open","French Open","Wimbledon","US Open"]
    slam_df = tennis_df[tennis_df["tournament"].isin(slams)].copy()
    agg = slam_df.groupby(["player","country","tour","tournament"]).agg(
        appearances = ("year","count"),
        titles      = ("is_winner","sum"),
        finals      = ("is_finalist","sum"),
        semis       = ("is_semifinalist","sum"),
        matches_won = ("matches_won","sum"),
        win_rate    = ("win_rate","mean"),
    ).reset_index()
    agg.to_csv(os.path.join(PROC_DIR, "tennis_slam_stats.csv"), index=False)
    print(f"  Tennis slam stats : {len(agg):,} rows")
    return agg


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def run_sports_pipeline():
    print("\n═══ FOOTBALL & TENNIS PREPROCESSING ═══")
    fb_m = process_football_matches()
    fb_p = process_football_players()
    build_football_team_stats(fb_m)
    build_football_team_year(fb_m)
    build_football_player_agg(fb_p)

    tn   = process_tennis()
    build_tennis_player_agg(tn)
    build_tennis_year_stats(tn)
    build_tennis_slam_stats(tn)
    print("═══ Done ═══\n")


if __name__ == "__main__":
    run_sports_pipeline()
