"""
Football & Tennis Dataset Generator
====================================
Football  : Simulated Premier League / Champions League-style matches (2010-2023)
            + player stats (goals, assists, cards)
Tennis    : Simulated ATP / WTA-style tournament results (2010-2023)
            + simulated Grand Slam performance records
All outputs are synthetic demonstration data, not historical match records.
"""

import pandas as pd
import numpy as np
import os

np.random.seed(99)

RAW_DIR = os.path.join(os.path.dirname(__file__), "raw")
os.makedirs(RAW_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
#  FOOTBALL
# ══════════════════════════════════════════════════════════════════════════════

PL_TEAMS = [
    "Manchester City", "Liverpool", "Chelsea", "Arsenal",
    "Manchester United", "Tottenham Hotspur", "Newcastle United",
    "Aston Villa", "West Ham United", "Brighton",
    "Leicester City", "Everton", "Wolverhampton",
    "Crystal Palace", "Brentford", "Fulham",
    "Southampton", "Nottingham Forest", "Leeds United", "Burnley",
]

UCL_TEAMS = [
    "Real Madrid", "Barcelona", "Bayern Munich", "Paris Saint-Germain",
    "Manchester City", "Liverpool", "Chelsea", "Juventus",
    "Borussia Dortmund", "Atletico Madrid", "AC Milan", "Inter Milan",
    "Porto", "Ajax", "Napoli", "Arsenal",
]

# Realistic strength ratings (0-1) based on historical dominance
TEAM_STRENGTH = {
    "Manchester City":    0.82, "Liverpool":          0.78,
    "Chelsea":            0.72, "Arsenal":            0.70,
    "Manchester United":  0.68, "Tottenham Hotspur":  0.65,
    "Newcastle United":   0.60, "Aston Villa":        0.58,
    "West Ham United":    0.55, "Brighton":           0.54,
    "Leicester City":     0.53, "Everton":            0.48,
    "Wolverhampton":      0.50, "Crystal Palace":     0.47,
    "Brentford":          0.49, "Fulham":             0.48,
    "Southampton":        0.44, "Nottingham Forest":  0.46,
    "Leeds United":       0.47, "Burnley":            0.43,
    "Real Madrid":        0.88, "Barcelona":          0.84,
    "Bayern Munich":      0.86, "Paris Saint-Germain":0.83,
    "Juventus":           0.75, "Borussia Dortmund":  0.74,
    "Atletico Madrid":    0.76, "AC Milan":           0.72,
    "Inter Milan":        0.73, "Porto":              0.68,
    "Ajax":               0.69, "Napoli":             0.71,
}

PL_VENUES = {
    "Manchester City":    "Etihad Stadium, Manchester",
    "Liverpool":          "Anfield, Liverpool",
    "Chelsea":            "Stamford Bridge, London",
    "Arsenal":            "Emirates Stadium, London",
    "Manchester United":  "Old Trafford, Manchester",
    "Tottenham Hotspur":  "Tottenham Hotspur Stadium, London",
    "Newcastle United":   "St. James' Park, Newcastle",
    "Aston Villa":        "Villa Park, Birmingham",
    "West Ham United":    "London Stadium, London",
    "Brighton":           "Amex Stadium, Brighton",
    "Leicester City":     "King Power Stadium, Leicester",
    "Everton":            "Goodison Park, Liverpool",
    "Wolverhampton":      "Molineux Stadium, Wolverhampton",
    "Crystal Palace":     "Selhurst Park, London",
    "Brentford":          "Gtech Community Stadium, London",
    "Fulham":             "Craven Cottage, London",
    "Southampton":        "St. Mary's Stadium, Southampton",
    "Nottingham Forest":  "City Ground, Nottingham",
    "Leeds United":       "Elland Road, Leeds",
    "Burnley":            "Turf Moor, Burnley",
}

FOOTBALL_PLAYERS = [
    # Man City
    {"name":"Erling Haaland",     "team":"Manchester City",    "position":"Forward",    "goals_pg":0.85, "assists_pg":0.20},
    {"name":"Kevin De Bruyne",    "team":"Manchester City",    "position":"Midfielder", "goals_pg":0.25, "assists_pg":0.55},
    {"name":"Phil Foden",         "team":"Manchester City",    "position":"Midfielder", "goals_pg":0.30, "assists_pg":0.35},
    {"name":"Ruben Dias",         "team":"Manchester City",    "position":"Defender",   "goals_pg":0.05, "assists_pg":0.04},
    # Liverpool
    {"name":"Mohamed Salah",      "team":"Liverpool",          "position":"Forward",    "goals_pg":0.70, "assists_pg":0.35},
    {"name":"Virgil van Dijk",    "team":"Liverpool",          "position":"Defender",   "goals_pg":0.06, "assists_pg":0.04},
    {"name":"Trent Alexander-Arnold","team":"Liverpool",       "position":"Defender",   "goals_pg":0.08, "assists_pg":0.30},
    {"name":"Darwin Nunez",       "team":"Liverpool",          "position":"Forward",    "goals_pg":0.45, "assists_pg":0.18},
    # Arsenal
    {"name":"Bukayo Saka",        "team":"Arsenal",            "position":"Midfielder", "goals_pg":0.35, "assists_pg":0.40},
    {"name":"Martin Odegaard",    "team":"Arsenal",            "position":"Midfielder", "goals_pg":0.28, "assists_pg":0.38},
    {"name":"Gabriel Martinelli", "team":"Arsenal",            "position":"Forward",    "goals_pg":0.38, "assists_pg":0.22},
    {"name":"William Saliba",     "team":"Arsenal",            "position":"Defender",   "goals_pg":0.04, "assists_pg":0.03},
    # Chelsea
    {"name":"Cole Palmer",        "team":"Chelsea",            "position":"Midfielder", "goals_pg":0.40, "assists_pg":0.35},
    {"name":"Nicolas Jackson",    "team":"Chelsea",            "position":"Forward",    "goals_pg":0.38, "assists_pg":0.15},
    # Man Utd
    {"name":"Bruno Fernandes",    "team":"Manchester United",  "position":"Midfielder", "goals_pg":0.32, "assists_pg":0.42},
    {"name":"Marcus Rashford",    "team":"Manchester United",  "position":"Forward",    "goals_pg":0.38, "assists_pg":0.20},
    {"name":"Rasmus Hojlund",     "team":"Manchester United",  "position":"Forward",    "goals_pg":0.42, "assists_pg":0.12},
    # Tottenham
    {"name":"Son Heung-min",      "team":"Tottenham Hotspur",  "position":"Forward",    "goals_pg":0.48, "assists_pg":0.28},
    {"name":"James Maddison",     "team":"Tottenham Hotspur",  "position":"Midfielder", "goals_pg":0.22, "assists_pg":0.38},
    # UCL players
    {"name":"Kylian Mbappe",      "team":"Paris Saint-Germain","position":"Forward",    "goals_pg":0.82, "assists_pg":0.30},
    {"name":"Robert Lewandowski", "team":"Bayern Munich",      "position":"Forward",    "goals_pg":0.78, "assists_pg":0.22},
    {"name":"Vinicius Jr",        "team":"Real Madrid",        "position":"Forward",    "goals_pg":0.55, "assists_pg":0.32},
    {"name":"Lamine Yamal",       "team":"Barcelona",          "position":"Forward",    "goals_pg":0.35, "assists_pg":0.42},
    {"name":"Jude Bellingham",    "team":"Real Madrid",        "position":"Midfielder", "goals_pg":0.40, "assists_pg":0.30},
]

COMPETITIONS = {
    "Premier League":      {"teams": PL_TEAMS,  "matches_per_season": 38},
    "UEFA Champions League":{"teams": UCL_TEAMS, "matches_per_season": 8},
    "FA Cup":              {"teams": PL_TEAMS,  "matches_per_season": 4},
}


def _sim_goals(str1, str2):
    """Simulate goals for both teams given strength ratings."""
    exp1 = 1.5 + (str1 - str2) * 2.0
    exp2 = 1.5 + (str2 - str1) * 2.0
    exp1 = max(0.4, min(3.5, exp1))
    exp2 = max(0.4, min(3.5, exp2))
    g1 = int(np.random.poisson(exp1))
    g2 = int(np.random.poisson(exp2))
    return g1, g2


def generate_football_matches():
    records = []
    match_id = 1
    years = range(2010, 2024)

    for year in years:
        for comp, cfg in COMPETITIONS.items():
            teams = cfg["teams"]
            # Round-robin pairs (home/away)
            pairs = []
            for i in range(len(teams)):
                for j in range(i + 1, len(teams)):
                    pairs.append((teams[i], teams[j]))
                    pairs.append((teams[j], teams[i]))
            np.random.shuffle(pairs)
            pairs = pairs[:cfg["matches_per_season"] * (len(teams) // 2)]

            month_start = 8 if comp == "Premier League" else 9
            for idx, (home, away) in enumerate(pairs):
                month = (month_start + idx // 30) % 12 + 1
                day   = np.random.randint(1, 28)
                date  = f"{year}-{month:02d}-{day:02d}"

                s_home = TEAM_STRENGTH.get(home, 0.55)
                s_away = TEAM_STRENGTH.get(away, 0.55)
                # Home advantage
                s_home_adj = min(1.0, s_home + 0.05)

                hg, ag = _sim_goals(s_home_adj, s_away)

                if hg > ag:
                    result, winner = "Home Win", home
                elif ag > hg:
                    result, winner = "Away Win", away
                else:
                    result, winner = "Draw", "Draw"

                venue = PL_VENUES.get(home, f"{home} Stadium")

                records.append({
                    "match_id":   match_id,
                    "season":     year,
                    "competition":comp,
                    "date":       date,
                    "home_team":  home,
                    "away_team":  away,
                    "home_goals": hg,
                    "away_goals": ag,
                    "total_goals":hg + ag,
                    "result":     result,
                    "winner":     winner,
                    "venue":      venue,
                    "home_shots": int(np.random.normal(14, 4)),
                    "away_shots": int(np.random.normal(11, 4)),
                    "home_possession": int(np.random.normal(
                        50 + (s_home - s_away) * 15, 6)),
                    "home_yellow_cards": int(np.random.poisson(1.5)),
                    "away_yellow_cards": int(np.random.poisson(1.8)),
                    "home_red_cards":    int(np.random.poisson(0.06)),
                    "away_red_cards":    int(np.random.poisson(0.08)),
                })
                match_id += 1

    df = pd.DataFrame(records)
    # Clip unrealistic values
    df["home_shots"]      = df["home_shots"].clip(2, 30)
    df["away_shots"]      = df["away_shots"].clip(2, 30)
    df["home_possession"] = df["home_possession"].clip(25, 75)
    return df


def generate_football_player_stats(matches_df):
    records = []
    stat_id = 1

    for player in FOOTBALL_PLAYERS:
        name     = player["name"]
        team     = player["team"]
        position = player["position"]
        gpg      = player["goals_pg"]
        apg      = player["assists_pg"]

        team_matches = matches_df[
            (matches_df["home_team"] == team) |
            (matches_df["away_team"] == team)
        ].copy()

        for _, match in team_matches.iterrows():
            # 10% chance player didn't play (injury/suspension)
            if np.random.random() < 0.10:
                continue

            is_home   = match["home_team"] == team
            team_goals= match["home_goals"] if is_home else match["away_goals"]

            # Goals scored this match (bounded by team goals)
            goals = min(int(np.random.poisson(gpg)), max(team_goals, 0))
            assists = min(int(np.random.poisson(apg)),
                         max(team_goals - goals, 0))

            minutes_played = int(np.random.choice(
                [45, 60, 75, 90, 90, 90, 90],
                p=[0.05, 0.08, 0.10, 0.10, 0.20, 0.22, 0.25]
            ))

            yellow = int(np.random.poisson(0.12))
            red    = int(np.random.poisson(0.01))
            shots  = goals + int(np.random.poisson(1.5))
            shots_on_target = min(shots, goals + int(np.random.poisson(0.8)))

            records.append({
                "stat_id":       stat_id,
                "match_id":      match["match_id"],
                "season":        match["season"],
                "competition":   match["competition"],
                "date":          match["date"],
                "player":        name,
                "team":          team,
                "opponent":      match["away_team"] if is_home else match["home_team"],
                "position":      position,
                "is_home":       int(is_home),
                "goals":         goals,
                "assists":       assists,
                "shots":         shots,
                "shots_on_target": shots_on_target,
                "minutes_played":  minutes_played,
                "yellow_cards":    yellow,
                "red_cards":       red,
                "match_result":    match["result"],
                "team_won":        1 if match["winner"] == team else 0,
            })
            stat_id += 1

    return pd.DataFrame(records)


# ══════════════════════════════════════════════════════════════════════════════
#  TENNIS
# ══════════════════════════════════════════════════════════════════════════════

GRAND_SLAMS = ["Australian Open", "French Open", "Wimbledon", "US Open"]

ATP_TOURNAMENTS = GRAND_SLAMS + [
    "ATP Finals", "Indian Wells Masters", "Miami Open",
    "Monte-Carlo Masters", "Madrid Open", "Italian Open",
    "Canadian Open", "Cincinnati Masters", "Shanghai Masters",
    "Paris Masters", "Vienna Open", "Basel Open",
    "Halle Open", "Queen's Club", "Rotterdam Open",
]

WTA_TOURNAMENTS = GRAND_SLAMS + [
    "WTA Finals", "Indian Wells Masters", "Miami Open",
    "Madrid Open", "Italian Open", "Canadian Open",
    "Cincinnati Masters", "Wuhan Open", "Beijing Open",
    "Stuttgart Open", "Birmingham Classic", "Eastbourne International",
    "Porsche Tennis Grand Prix", "Prague Open",
]

SURFACE_MAP = {
    "Australian Open":       "Hard",
    "French Open":           "Clay",
    "Wimbledon":             "Grass",
    "US Open":               "Hard",
    "ATP Finals":            "Hard (Indoor)",
    "WTA Finals":            "Hard (Indoor)",
    "Indian Wells Masters":  "Hard",
    "Miami Open":            "Hard",
    "Monte-Carlo Masters":   "Clay",
    "Madrid Open":           "Clay",
    "Italian Open":          "Clay",
    "Canadian Open":         "Hard",
    "Cincinnati Masters":    "Hard",
    "Shanghai Masters":      "Hard",
    "Paris Masters":         "Hard (Indoor)",
    "Vienna Open":           "Hard (Indoor)",
    "Basel Open":            "Hard (Indoor)",
    "Halle Open":            "Grass",
    "Queen's Club":          "Grass",
    "Rotterdam Open":        "Hard (Indoor)",
    "Wuhan Open":            "Hard",
    "Beijing Open":          "Hard",
    "Stuttgart Open":        "Clay/Grass",
    "Birmingham Classic":    "Grass",
    "Eastbourne International":"Grass",
    "Porsche Tennis Grand Prix":"Clay",
    "Prague Open":           "Clay",
}

PRESTIGE_MAP = {
    "Australian Open":5, "French Open":5, "Wimbledon":5, "US Open":5,
    "ATP Finals":4, "WTA Finals":4,
    "Indian Wells Masters":4, "Miami Open":4,
    "Monte-Carlo Masters":3, "Madrid Open":3, "Italian Open":3,
    "Canadian Open":3, "Cincinnati Masters":3, "Shanghai Masters":3,
    "Paris Masters":3,
}

ATP_PLAYERS = [
    {"name":"Novak Djokovic",  "country":"Serbia",      "peak_rank":1,  "win_rate":0.83, "active_from":2010, "active_to":2024},
    {"name":"Rafael Nadal",    "country":"Spain",        "peak_rank":1,  "win_rate":0.81, "active_from":2010, "active_to":2024},
    {"name":"Roger Federer",   "country":"Switzerland",  "peak_rank":1,  "win_rate":0.82, "active_from":2010, "active_to":2022},
    {"name":"Carlos Alcaraz",  "country":"Spain",        "peak_rank":1,  "win_rate":0.79, "active_from":2021, "active_to":2024},
    {"name":"Jannik Sinner",   "country":"Italy",        "peak_rank":1,  "win_rate":0.78, "active_from":2020, "active_to":2024},
    {"name":"Daniil Medvedev", "country":"Russia",       "peak_rank":1,  "win_rate":0.76, "active_from":2017, "active_to":2024},
    {"name":"Alexander Zverev","country":"Germany",      "peak_rank":2,  "win_rate":0.72, "active_from":2016, "active_to":2024},
    {"name":"Andy Murray",     "country":"Great Britain","peak_rank":1,  "win_rate":0.74, "active_from":2010, "active_to":2023},
    {"name":"Stefanos Tsitsipas","country":"Greece",     "peak_rank":3,  "win_rate":0.71, "active_from":2018, "active_to":2024},
    {"name":"Stan Wawrinka",   "country":"Switzerland",  "peak_rank":3,  "win_rate":0.68, "active_from":2010, "active_to":2022},
]

WTA_PLAYERS = [
    {"name":"Serena Williams",  "country":"USA",          "peak_rank":1, "win_rate":0.84, "active_from":2010, "active_to":2022},
    {"name":"Iga Swiatek",      "country":"Poland",       "peak_rank":1, "win_rate":0.81, "active_from":2019, "active_to":2024},
    {"name":"Ashleigh Barty",   "country":"Australia",    "peak_rank":1, "win_rate":0.79, "active_from":2015, "active_to":2022},
    {"name":"Naomi Osaka",      "country":"Japan",        "peak_rank":1, "win_rate":0.75, "active_from":2018, "active_to":2024},
    {"name":"Simona Halep",     "country":"Romania",      "peak_rank":1, "win_rate":0.76, "active_from":2010, "active_to":2023},
    {"name":"Aryna Sabalenka",  "country":"Belarus",      "peak_rank":1, "win_rate":0.78, "active_from":2018, "active_to":2024},
    {"name":"Caroline Wozniacki","country":"Denmark",     "peak_rank":1, "win_rate":0.73, "active_from":2010, "active_to":2020},
    {"name":"Angelique Kerber", "country":"Germany",      "peak_rank":1, "win_rate":0.72, "active_from":2010, "active_to":2023},
    {"name":"Victoria Azarenka","country":"Belarus",      "peak_rank":1, "win_rate":0.74, "active_from":2010, "active_to":2023},
    {"name":"Coco Gauff",       "country":"USA",          "peak_rank":2, "win_rate":0.74, "active_from":2020, "active_to":2024},
]

ROUNDS = ["R128","R64","R32","R16","QF","SF","F"]
ROUNDS_SMALL = ["R32","R16","QF","SF","F"]  # smaller non-slam tournaments


def generate_tennis_results():
    records = []
    result_id = 1
    years = range(2010, 2024)

    for player_list, tour, tournaments in [
        (ATP_PLAYERS, "ATP", ATP_TOURNAMENTS),
        (WTA_PLAYERS, "WTA", WTA_TOURNAMENTS),
    ]:
        for player in player_list:
            name  = player["name"]
            wrate = player["win_rate"]
            af    = player["active_from"]
            at    = player["active_to"]

            for year in years:
                if year < af or year > at:
                    continue

                # Career trajectory: peak years have better win rate
                career_mid = (af + at) / 2
                dist_from_peak = abs(year - career_mid) / max(at - af, 1)
                adjusted_wr = wrate - dist_from_peak * 0.08
                adjusted_wr = max(0.45, min(0.92, adjusted_wr))

                # Pick tournaments entered this year
                n_entered = np.random.randint(8, min(18, len(tournaments)))
                entered = np.random.choice(tournaments, size=n_entered,
                                           replace=False).tolist()

                for tourn in entered:
                    is_slam    = tourn in GRAND_SLAMS
                    prestige   = PRESTIGE_MAP.get(tourn, 2)
                    surface    = SURFACE_MAP.get(tourn, "Hard")
                    round_list = ROUNDS if is_slam else ROUNDS_SMALL

                    # Surface preference modifiers
                    surf_mod = 0.0
                    if name in ["Rafael Nadal"] and surface == "Clay":
                        surf_mod = 0.08
                    if name in ["Roger Federer"] and surface == "Grass":
                        surf_mod = 0.06
                    if name in ["Novak Djokovic"] and surface == "Hard":
                        surf_mod = 0.04
                    if name in ["Iga Swiatek"] and surface == "Clay":
                        surf_mod = 0.07

                    eff_wr = min(0.95, adjusted_wr + surf_mod)

                    # Simulate round progression
                    exit_round_idx = 0
                    for r_idx in range(len(round_list)):
                        if np.random.random() < eff_wr:
                            exit_round_idx = r_idx
                        else:
                            break
                        if r_idx == len(round_list) - 1:
                            break

                    round_reached = round_list[exit_round_idx]
                    is_winner  = (exit_round_idx == len(round_list) - 1)
                    is_finalist= (round_reached == "F")
                    is_semi    = round_reached in ["SF", "F"]

                    # Sets (3-set or 5-set format)
                    max_sets = 5 if is_slam and tour == "ATP" else 3
                    sets_won  = exit_round_idx + 1
                    sets_lost = max(0, exit_round_idx - 1)
                    matches_played_tourn = exit_round_idx + 1
                    matches_won_tourn    = exit_round_idx
                    matches_lost_tourn   = 1 if not is_winner else 0

                    # Aces / double faults (per match estimate)
                    aces_total = int(np.random.poisson(8) * matches_won_tourn)
                    dfs_total  = int(np.random.poisson(3) * matches_played_tourn)

                    records.append({
                        "result_id":      result_id,
                        "year":           year,
                        "tournament":     tourn,
                        "tour":           tour,
                        "surface":        surface,
                        "prestige":       prestige,
                        "is_grand_slam":  int(is_slam),
                        "player":         name,
                        "country":        player["country"],
                        "round_reached":  round_reached,
                        "is_winner":      int(is_winner),
                        "is_finalist":    int(is_finalist),
                        "is_semifinalist":int(is_semi),
                        "matches_played": matches_played_tourn,
                        "matches_won":    matches_won_tourn,
                        "matches_lost":   matches_lost_tourn,
                        "sets_won":       sets_won,
                        "sets_lost":      sets_lost,
                        "aces":           aces_total,
                        "double_faults":  dfs_total,
                    })
                    result_id += 1

    return pd.DataFrame(records)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Generating Football matches...")
    fb_matches = generate_football_matches()
    fb_matches.to_csv(os.path.join(RAW_DIR, "football_matches.csv"), index=False)
    print(f"  Football matches : {len(fb_matches):,} records")

    print("Generating Football player stats...")
    fb_players = generate_football_player_stats(fb_matches)
    fb_players.to_csv(os.path.join(RAW_DIR, "football_player_stats.csv"), index=False)
    print(f"  Football player stats : {len(fb_players):,} records")

    print("Generating Tennis results...")
    tennis = generate_tennis_results()
    tennis.to_csv(os.path.join(RAW_DIR, "tennis_results.csv"), index=False)
    print(f"  Tennis results : {len(tennis):,} records")

    total = len(fb_matches) + len(fb_players) + len(tennis)
    print(f"\nTotal new records: {total:,}")
    print("Done.")
