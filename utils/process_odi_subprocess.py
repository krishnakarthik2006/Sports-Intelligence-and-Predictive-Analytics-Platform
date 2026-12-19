"""
Standalone ODI processor — run as a subprocess to avoid memory conflicts
with the IPL deliveries data already in memory.
Writes:
  data/processed/odi_matches.csv
  data/processed/odi_player_stats.csv
"""

import os, gc, sys
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL = os.path.join(BASE, "data", "real")
PROC = os.path.join(BASE, "data", "processed")
os.makedirs(PROC, exist_ok=True)

def rp(f): return os.path.join(REAL, f)
def pp(f): return os.path.join(PROC, f)


def main():
    print("[ODI] Step 1: identify recent match IDs (chunked)...", flush=True)

    id_rows = []
    for chunk in pd.read_csv(rp("ODI_Match_Data.csv"),
                             usecols=["match_id", "start_date"],
                             low_memory=False, chunksize=150_000,
                             on_bad_lines="skip"):
        chunk = chunk.drop_duplicates("match_id")
        id_rows.append(chunk)
        print(f"  id chunk {len(id_rows)}: {len(chunk)} unique matches", flush=True)

    id_df = pd.concat(id_rows, ignore_index=True).drop_duplicates("match_id")
    del id_rows; gc.collect()
    id_df["start_date"] = pd.to_datetime(id_df["start_date"], errors="coerce")
    recent_ids = set(
        id_df.sort_values("start_date", ascending=False)
             .head(600)["match_id"].tolist()
    )
    del id_df; gc.collect()
    print(f"[ODI] Step 1 complete: {len(recent_ids)} match IDs selected", flush=True)

    print("[ODI] Step 2: reading delivery rows for selected matches...", flush=True)
    use_cols = ["match_id", "season", "start_date", "venue", "innings",
                "batting_team", "bowling_team", "striker", "bowler",
                "runs_off_bat", "extras", "wides", "noballs",
                "wicket_type", "player_dismissed"]
    kept = []
    for i, chunk in enumerate(pd.read_csv(
            rp("ODI_Match_Data.csv"),
            usecols=use_cols, low_memory=False,
            chunksize=150_000, on_bad_lines="skip")):
        sub = chunk[chunk["match_id"].isin(recent_ids)].copy()
        if len(sub) > 0:
            kept.append(sub)
        print(f"  data chunk {i+1}: {len(chunk):,} read | {len(sub):,} kept", flush=True)

    df = pd.concat(kept, ignore_index=True)
    del kept; gc.collect()
    print(f"[ODI] Loaded {len(df):,} deliveries from {df['match_id'].nunique()} matches", flush=True)

    # ── Clean ──────────────────────────────────────────────────────────────────
    df["start_date"]   = pd.to_datetime(df["start_date"], errors="coerce")
    df["runs_off_bat"] = pd.to_numeric(df["runs_off_bat"], errors="coerce").fillna(0).astype(int)
    df["extras"]       = pd.to_numeric(df["extras"],       errors="coerce").fillna(0).astype(int)
    df["wides"]        = pd.to_numeric(df["wides"],        errors="coerce").fillna(0)
    df["noballs"]      = pd.to_numeric(df["noballs"],      errors="coerce").fillna(0)
    df["wicket_type"]      = df["wicket_type"].fillna("").astype(str).str.strip().replace("nan","")
    df["player_dismissed"] = df["player_dismissed"].fillna("").astype(str).str.strip().replace("nan","")
    df.dropna(subset=["batting_team","bowling_team","striker","bowler"], inplace=True)

    # Feature flags
    df["total_runs"] = df["runs_off_bat"] + df["extras"]
    df["is_wicket"]  = (df["wicket_type"] != "").astype(int)
    df["is_four"]    = (df["runs_off_bat"] == 4).astype(int)
    df["is_six"]     = (df["runs_off_bat"] == 6).astype(int)
    df["is_wide"]    = (df["wides"] > 0).astype(int)
    df["is_dot"]     = (df["total_runs"] == 0).astype(int)
    df["year"]       = df["start_date"].dt.year
    df["legal_ball"] = (df["is_wide"] == 0).astype("int8")
    print("[ODI] Features computed", flush=True)

    # ── Match-level aggregation ────────────────────────────────────────────────
    print("[ODI] Aggregating to match level...", flush=True)
    ms = df.groupby(
        ["match_id","innings","batting_team","bowling_team","start_date","venue","year"],
        observed=True, sort=False
    ).agg(
        runs    = ("runs_off_bat","sum"),
        extras  = ("extras",      "sum"),
        wickets = ("is_wicket",   "sum"),
        balls   = ("legal_ball",  "sum"),
        fours   = ("is_four",     "sum"),
        sixes   = ("is_six",      "sum"),
    ).reset_index()
    ms["total_runs"] = ms["runs"] + ms["extras"]
    ms["overs"]      = (ms["balls"] / 6).round(1)
    ms["run_rate"]   = np.where(ms["overs"]>0,(ms["total_runs"]/ms["overs"]).round(2),0.0)

    inn1 = ms[ms["innings"]==1].copy()
    inn2 = ms[ms["innings"]==2].copy()

    # inn1 has: match_id, innings, batting_team, bowling_team, start_date, venue, year, ...
    # inn2 merge brings in: batting_team_y (the chasing team), total_runs_i2, wickets_i2, run_rate_i2
    odi_m = inn1.merge(
        inn2[["match_id","batting_team","total_runs","wickets","run_rate"]].rename(
            columns={"batting_team":"team2","total_runs":"team2_score",
                     "wickets":"team2_wickets","run_rate":"team2_run_rate"}
        ),
        on="match_id", how="inner"
    )
    # inn1's batting_team = team that batted first
    odi_m.rename(columns={
        "batting_team":  "team1",
        "bowling_team":  "team2_bowl",
        "total_runs":    "team1_score",
        "wickets":       "team1_wickets",
        "run_rate":      "team1_run_rate",
    }, inplace=True)
    odi_m["winner"]           = np.where(odi_m["team1_score"]>odi_m["team2_score"],odi_m["team1"],odi_m["team2"])
    odi_m["run_diff"]         = odi_m["team1_score"] - odi_m["team2_score"]
    odi_m["batting_first_won"]= (odi_m["team1"]==odi_m["winner"]).astype(int)
    odi_m["format"]           = "ODI"
    odi_m["tournament"]       = "International ODI"
    odi_m["toss_winner"]      = odi_m["team1"]
    odi_m["toss_decision"]    = "bat"
    odi_m["toss_match_win"]   = odi_m["batting_first_won"]
    odi_m["batting_first_team"] = odi_m["team1"]
    odi_m["is_no_result"]     = 0
    odi_m["win_by_runs"]      = np.where(odi_m["run_diff"]>0,odi_m["run_diff"],0)
    odi_m["win_by_wickets"]   = np.where(odi_m["run_diff"]<0,10-odi_m["team2_wickets"],0)
    odi_m["month"]            = odi_m["start_date"].dt.month
    odi_m["month_name"]       = odi_m["start_date"].dt.strftime("%b")
    odi_m["date"]             = odi_m["start_date"]
    odi_m["season"]           = odi_m["year"]
    odi_m["stage"]            = "International"
    odi_m["player_of_match"]  = "Unknown"
    odi_m["city"]             = odi_m["venue"].str.split(",").str[-1].str.strip()
    odi_m["toss_field_first"] = 0
    odi_m["match_id"]         = odi_m["match_id"].astype(str) + "_odi"
    print(f"[ODI] Match records: {len(odi_m):,}", flush=True)

    # ── Player-level aggregation ───────────────────────────────────────────────
    print("[ODI] Building player stats...", flush=True)
    ps   = df[["match_id","batting_team","bowling_team","start_date","year","venue",
               "striker","bowler","runs_off_bat","is_wicket",
               "is_four","is_six","is_wide","is_dot","total_runs"]].copy()
    lgps = ps[ps["is_wide"]==0].copy()

    bat_o = ps.groupby(["match_id","striker","batting_team","start_date","year","venue"],
                       observed=True, sort=False).agg(
        bat_runs     = ("runs_off_bat","sum"),
        bat_balls    = ("is_wide",     lambda x:(x==0).sum()),
        bat_fours    = ("is_four",     "sum"),
        bat_sixes    = ("is_six",      "sum"),
        is_dismissed = ("is_wicket",   "max"),
    ).reset_index()
    bat_o.rename(columns={"striker":"player","batting_team":"team"}, inplace=True)
    gc.collect()

    bwl_o = lgps.groupby(["match_id","bowler","bowling_team","start_date","year","venue"],
                          observed=True, sort=False).agg(
        bowl_balls   = ("total_runs","count"),
        bowl_runs    = ("total_runs","sum"),
        bowl_wickets = ("is_wicket", "sum"),
        bowl_dots    = ("is_dot",    "sum"),
    ).reset_index()
    bwl_o.rename(columns={"bowler":"player","bowling_team":"opp_bowl_team"}, inplace=True)
    bwl_o["bowl_overs"] = (bwl_o["bowl_balls"]//6+(bwl_o["bowl_balls"]%6)/10).round(1)
    del ps, lgps, df; gc.collect()

    odi_ps = bat_o.merge(
        bwl_o[["match_id","player","bowl_overs","bowl_runs","bowl_wickets","bowl_dots","bowl_balls"]],
        on=["match_id","player"], how="left"
    )
    for c in ["bowl_overs","bowl_runs","bowl_wickets","bowl_dots","bowl_balls"]:
        odi_ps[c] = odi_ps[c].fillna(0)

    # Map opponent/winner
    mid_map = odi_m.set_index("match_id")[["team1","team2","winner"]].to_dict("index")
    def _opp(row):
        mid = str(row["match_id"])+"_odi"
        info = mid_map.get(mid,{})
        return info.get("team2","Unknown") if row["team"]==info.get("team1","") else info.get("team1","Unknown")
    def _won(row):
        mid = str(row["match_id"])+"_odi"
        info = mid_map.get(mid,{})
        return 1 if row["team"]==info.get("winner","") else 0

    odi_ps["opponent"]   = odi_ps.apply(_opp, axis=1)
    odi_ps["player_won"] = odi_ps.apply(_won, axis=1)

    odi_ps["bat_strike_rate"] = np.where(odi_ps["bat_balls"]>0,
                                          (odi_ps["bat_runs"]/odi_ps["bat_balls"]*100).round(2),0.0)
    odi_ps["is_fifty"]       = (odi_ps["bat_runs"]>=50).astype(int)
    odi_ps["is_hundred"]     = (odi_ps["bat_runs"]>=100).astype(int)
    odi_ps["is_duck"]        = ((odi_ps["bat_runs"]==0)&(odi_ps["is_dismissed"]==1)).astype(int)
    odi_ps["bowl_economy"]   = np.where(odi_ps["bowl_overs"]>0,
                                         (odi_ps["bowl_runs"]/odi_ps["bowl_overs"]).round(2),0.0)
    odi_ps["is_four_wicket"] = (odi_ps["bowl_wickets"]>=4).astype(int)
    odi_ps["is_five_wicket"] = (odi_ps["bowl_wickets"]>=5).astype(int)
    odi_ps["role"]           = np.where(
        (odi_ps["bat_balls"]>=10)&(odi_ps["bowl_balls"]>=6),"All-Rounder",
        np.where(odi_ps["bat_balls"]>=10,"Batsman",
        np.where(odi_ps["bowl_balls"]>=6,"Bowler","Batsman")))
    odi_ps["format"]     = "ODI"
    odi_ps["tournament"] = "International ODI"
    odi_ps["date"]       = odi_ps["start_date"]
    odi_ps["season"]     = odi_ps["year"]
    odi_ps["match_id"]   = odi_ps["match_id"].astype(str)+"_odi"
    print(f"[ODI] Player stats rows: {len(odi_ps):,}", flush=True)

    # ── Save ───────────────────────────────────────────────────────────────────
    odi_m.to_csv(pp("odi_matches.csv"), index=False)
    odi_ps.to_csv(pp("odi_player_stats.csv"), index=False)
    print(f"[ODI] Saved odi_matches.csv ({len(odi_m):,} rows)", flush=True)
    print(f"[ODI] Saved odi_player_stats.csv ({len(odi_ps):,} rows)", flush=True)
    print("[ODI] SUBPROCESS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
