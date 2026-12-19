"""
Dataset Generator for Sports Performance Analytics
Generates realistic cricket and badminton datasets based on real-world patterns.
Cricket: IPL match data (2008-2023) + ODI/T20I international matches
Badminton: BWF tournament results (2010-2023)
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

# ─────────────────────────────────────────────
# CRICKET: IPL + International match dataset
# ─────────────────────────────────────────────

IPL_TEAMS = [
    "Mumbai Indians", "Chennai Super Kings", "Royal Challengers Bangalore",
    "Kolkata Knight Riders", "Delhi Capitals", "Punjab Kings",
    "Rajasthan Royals", "Sunrisers Hyderabad", "Gujarat Titans",
    "Lucknow Super Giants"
]

IPL_VENUES = [
    "Wankhede Stadium, Mumbai",
    "M. A. Chidambaram Stadium, Chennai",
    "M. Chinnaswamy Stadium, Bangalore",
    "Eden Gardens, Kolkata",
    "Arun Jaitley Stadium, Delhi",
    "Punjab Cricket Association Stadium, Mohali",
    "Sawai Mansingh Stadium, Jaipur",
    "Rajiv Gandhi International Cricket Stadium, Hyderabad",
    "Narendra Modi Stadium, Ahmedabad",
    "BRSABV Ekana Cricket Stadium, Lucknow",
    "Dr. DY Patil Sports Academy, Mumbai",
    "Brabourne Stadium, Mumbai"
]

# Real IPL players mapped to teams with realistic stats profiles
PLAYER_PROFILES = {
    # Mumbai Indians
    "Rohit Sharma":       {"team": "Mumbai Indians", "role": "Batsman",    "avg": 31, "sr": 130, "wkts_avg": 0},
    "Jasprit Bumrah":     {"team": "Mumbai Indians", "role": "Bowler",     "avg": 4,  "sr": 100, "wkts_avg": 1.8},
    "Hardik Pandya":      {"team": "Mumbai Indians", "role": "All-Rounder","avg": 28, "sr": 145, "wkts_avg": 0.9},
    "Suryakumar Yadav":   {"team": "Mumbai Indians", "role": "Batsman",    "avg": 33, "sr": 148, "wkts_avg": 0},
    "Ishan Kishan":       {"team": "Mumbai Indians", "role": "Batsman",    "avg": 25, "sr": 135, "wkts_avg": 0},
    # CSK
    "MS Dhoni":           {"team": "Chennai Super Kings", "role": "Batsman",    "avg": 38, "sr": 136, "wkts_avg": 0},
    "Ravindra Jadeja":    {"team": "Chennai Super Kings", "role": "All-Rounder","avg": 26, "sr": 130, "wkts_avg": 0.8},
    "Faf du Plessis":     {"team": "Chennai Super Kings", "role": "Batsman",    "avg": 34, "sr": 133, "wkts_avg": 0},
    "Deepak Chahar":      {"team": "Chennai Super Kings", "role": "Bowler",     "avg": 5,  "sr": 100, "wkts_avg": 1.4},
    "Ambati Rayudu":      {"team": "Chennai Super Kings", "role": "Batsman",    "avg": 26, "sr": 127, "wkts_avg": 0},
    # RCB
    "Virat Kohli":        {"team": "Royal Challengers Bangalore", "role": "Batsman",    "avg": 37, "sr": 130, "wkts_avg": 0},
    "AB de Villiers":     {"team": "Royal Challengers Bangalore", "role": "Batsman",    "avg": 39, "sr": 158, "wkts_avg": 0},
    "Glenn Maxwell":      {"team": "Royal Challengers Bangalore", "role": "All-Rounder","avg": 29, "sr": 153, "wkts_avg": 0.5},
    "Mohammed Siraj":     {"team": "Royal Challengers Bangalore", "role": "Bowler",     "avg": 6,  "sr": 100, "wkts_avg": 1.5},
    "Harshal Patel":      {"team": "Royal Challengers Bangalore", "role": "Bowler",     "avg": 8,  "sr": 100, "wkts_avg": 1.6},
    # KKR
    "Andre Russell":      {"team": "Kolkata Knight Riders", "role": "All-Rounder","avg": 30, "sr": 177, "wkts_avg": 1.0},
    "Sunil Narine":       {"team": "Kolkata Knight Riders", "role": "All-Rounder","avg": 22, "sr": 160, "wkts_avg": 1.2},
    "Shubman Gill":       {"team": "Kolkata Knight Riders", "role": "Batsman",    "avg": 32, "sr": 129, "wkts_avg": 0},
    "Pat Cummins":        {"team": "Kolkata Knight Riders", "role": "Bowler",     "avg": 9,  "sr": 100, "wkts_avg": 1.4},
    # DC
    "Rishabh Pant":       {"team": "Delhi Capitals", "role": "Batsman",    "avg": 32, "sr": 148, "wkts_avg": 0},
    "David Warner":       {"team": "Delhi Capitals", "role": "Batsman",    "avg": 41, "sr": 140, "wkts_avg": 0},
    "Axar Patel":         {"team": "Delhi Capitals", "role": "All-Rounder","avg": 20, "sr": 135, "wkts_avg": 1.0},
    "Anrich Nortje":      {"team": "Delhi Capitals", "role": "Bowler",     "avg": 8,  "sr": 100, "wkts_avg": 1.5},
    # PBKS
    "KL Rahul":           {"team": "Punjab Kings", "role": "Batsman",    "avg": 47, "sr": 136, "wkts_avg": 0},
    "Shikhar Dhawan":     {"team": "Punjab Kings", "role": "Batsman",    "avg": 34, "sr": 126, "wkts_avg": 0},
    "Arshdeep Singh":     {"team": "Punjab Kings", "role": "Bowler",     "avg": 7,  "sr": 100, "wkts_avg": 1.5},
    "Sam Curran":         {"team": "Punjab Kings", "role": "All-Rounder","avg": 22, "sr": 140, "wkts_avg": 0.9},
    # RR
    "Sanju Samson":       {"team": "Rajasthan Royals", "role": "Batsman",    "avg": 35, "sr": 142, "wkts_avg": 0},
    "Jos Buttler":        {"team": "Rajasthan Royals", "role": "Batsman",    "avg": 43, "sr": 149, "wkts_avg": 0},
    "Yuzvendra Chahal":   {"team": "Rajasthan Royals", "role": "Bowler",     "avg": 6,  "sr": 100, "wkts_avg": 1.7},
    "Shimron Hetmyer":    {"team": "Rajasthan Royals", "role": "Batsman",    "avg": 27, "sr": 152, "wkts_avg": 0},
    # SRH
    "David Warner (SRH)": {"team": "Sunrisers Hyderabad", "role": "Batsman",    "avg": 43, "sr": 141, "wkts_avg": 0},
    "Kane Williamson":    {"team": "Sunrisers Hyderabad", "role": "Batsman",    "avg": 35, "sr": 122, "wkts_avg": 0},
    "Bhuvneshwar Kumar":  {"team": "Sunrisers Hyderabad", "role": "Bowler",     "avg": 7,  "sr": 100, "wkts_avg": 1.4},
    "Rashid Khan":        {"team": "Sunrisers Hyderabad", "role": "Bowler",     "avg": 5,  "sr": 100, "wkts_avg": 1.8},
    # GT
    "Hardik Pandya (GT)": {"team": "Gujarat Titans", "role": "All-Rounder","avg": 30, "sr": 148, "wkts_avg": 1.0},
    "Shubman Gill (GT)":  {"team": "Gujarat Titans", "role": "Batsman",    "avg": 35, "sr": 133, "wkts_avg": 0},
    "Mohammed Shami":     {"team": "Gujarat Titans", "role": "Bowler",     "avg": 7,  "sr": 100, "wkts_avg": 1.9},
    # LSG
    "KL Rahul (LSG)":     {"team": "Lucknow Super Giants", "role": "Batsman",    "avg": 46, "sr": 135, "wkts_avg": 0},
    "Quinton de Kock":    {"team": "Lucknow Super Giants", "role": "Batsman",    "avg": 33, "sr": 138, "wkts_avg": 0},
    "Ravi Bishnoi":       {"team": "Lucknow Super Giants", "role": "Bowler",     "avg": 7,  "sr": 100, "wkts_avg": 1.5},
}

IPL_TOURNAMENTS = {
    2008: "IPL 2008", 2009: "IPL 2009", 2010: "IPL 2010",
    2011: "IPL 2011", 2012: "IPL 2012", 2013: "IPL 2013",
    2014: "IPL 2014", 2015: "IPL 2015", 2016: "IPL 2016",
    2017: "IPL 2017", 2018: "IPL 2018", 2019: "IPL 2019",
    2020: "IPL 2020", 2021: "IPL 2021", 2022: "IPL 2022",
    2023: "IPL 2023"
}

# Win rates based on actual IPL history
TEAM_WIN_RATES = {
    "Mumbai Indians": 0.57,
    "Chennai Super Kings": 0.59,
    "Royal Challengers Bangalore": 0.47,
    "Kolkata Knight Riders": 0.52,
    "Delhi Capitals": 0.49,
    "Punjab Kings": 0.46,
    "Rajasthan Royals": 0.50,
    "Sunrisers Hyderabad": 0.52,
    "Gujarat Titans": 0.62,
    "Lucknow Super Giants": 0.55,
}

def generate_ipl_matches():
    records = []
    match_id = 1
    # Each season: 14 teams play round-robin (approx 60 matches)
    active_teams_by_year = {
        2008: IPL_TEAMS[:8],
        2009: IPL_TEAMS[:8],
        2010: IPL_TEAMS[:8],
        2011: IPL_TEAMS[:8],
        2012: IPL_TEAMS[:8],
        2013: IPL_TEAMS[:8],
        2014: IPL_TEAMS[:8],
        2015: IPL_TEAMS[:8],
        2016: IPL_TEAMS[:8],
        2017: IPL_TEAMS[:8],
        2018: IPL_TEAMS[:8],
        2019: IPL_TEAMS[:8],
        2020: IPL_TEAMS[:8],
        2021: IPL_TEAMS[:8],
        2022: IPL_TEAMS,       # 10 teams from 2022
        2023: IPL_TEAMS,
    }

    months = {
        2008: ("2008-04-18", "2008-06-01"),
        2009: ("2009-04-18", "2009-05-24"),
        2010: ("2010-03-12", "2010-04-25"),
        2011: ("2011-04-08", "2011-05-28"),
        2012: ("2012-04-04", "2012-05-27"),
        2013: ("2013-04-03", "2013-05-26"),
        2014: ("2014-04-16", "2014-06-01"),
        2015: ("2015-04-08", "2015-05-24"),
        2016: ("2016-04-09", "2016-05-29"),
        2017: ("2017-04-05", "2017-05-21"),
        2018: ("2018-04-07", "2018-05-27"),
        2019: ("2019-03-23", "2019-05-12"),
        2020: ("2020-09-19", "2020-11-10"),
        2021: ("2021-04-09", "2021-10-15"),
        2022: ("2022-03-26", "2022-05-29"),
        2023: ("2023-04-07", "2023-05-28"),
    }

    for year, teams in active_teams_by_year.items():
        start_date = pd.to_datetime(months[year][0])
        end_date   = pd.to_datetime(months[year][1])
        date_range = (end_date - start_date).days

        # Generate round-robin pairs
        pairs = []
        for i in range(len(teams)):
            for j in range(i + 1, len(teams)):
                pairs.append((teams[i], teams[j]))
                pairs.append((teams[j], teams[i]))  # home/away concept
        np.random.shuffle(pairs)
        # limit to ~60 matches per season
        pairs = pairs[:60]

        for team1, team2 in pairs:
            match_date = start_date + pd.to_timedelta(np.random.randint(0, date_range), unit='D')
            venue = np.random.choice(IPL_VENUES)

            # Toss
            toss_winner = np.random.choice([team1, team2])
            toss_decision = np.random.choice(["bat", "field"], p=[0.4, 0.6])

            # Score generation (T20 realistic ranges)
            t1_score = int(np.random.normal(165, 20))
            t1_score = max(100, min(230, t1_score))
            t1_wickets = int(np.random.randint(3, 11))
            t1_overs = 20.0

            # Second innings – depends on target
            win_prob_t1 = TEAM_WIN_RATES[team1]
            t1_wins = np.random.random() < win_prob_t1

            if t1_wins:
                t2_score = int(t1_score - np.random.randint(1, 40))
                t2_score = max(80, t2_score)
                t2_wickets = int(np.random.randint(5, 11))
                winner = team1
                margin = f"{t1_score - t2_score} runs"
                result_type = "runs"
            else:
                t2_score = int(t1_score + np.random.randint(1, 20))
                t2_score = min(250, t2_score)
                t2_wickets = int(np.random.randint(1, 8))
                winner = team2
                margin = f"{10 - t2_wickets} wickets"
                result_type = "wickets"

            records.append({
                "match_id": match_id,
                "season": year,
                "tournament": IPL_TOURNAMENTS[year],
                "format": "T20",
                "date": match_date.strftime("%Y-%m-%d"),
                "venue": venue,
                "city": venue.split(",")[-1].strip(),
                "team1": team1,
                "team2": team2,
                "toss_winner": toss_winner,
                "toss_decision": toss_decision,
                "team1_score": t1_score,
                "team1_wickets": t1_wickets,
                "team1_overs": t1_overs,
                "team2_score": t2_score,
                "team2_wickets": t2_wickets,
                "team2_overs": min(20.0, round(t2_score / 8.5, 1)),
                "winner": winner,
                "margin": margin,
                "result_type": result_type,
                "player_of_match": np.random.choice(
                    [p for p, v in PLAYER_PROFILES.items() if v["team"] == winner] or list(PLAYER_PROFILES.keys())
                ),
            })
            match_id += 1

    df = pd.DataFrame(records)
    return df


def generate_player_stats(matches_df):
    """Generate ball-by-ball style aggregated player stats from match data."""
    records = []
    players = list(PLAYER_PROFILES.keys())

    for player_name, profile in PLAYER_PROFILES.items():
        team = profile["team"]
        role = profile["role"]

        # Get matches involving this player's team
        team_matches = matches_df[
            (matches_df["team1"] == team) | (matches_df["team2"] == team)
        ].copy()

        for _, match in team_matches.iterrows():
            season = match["season"]
            is_batting_team = np.random.random() < 0.9  # player almost always plays

            if not is_batting_team:
                continue

            # Batting stats
            if role in ["Batsman", "All-Rounder"]:
                runs = max(0, int(np.random.normal(profile["avg"] * 0.7, profile["avg"] * 0.4)))
                balls = max(runs, int(runs / (profile["sr"] / 100) + np.random.randint(0, 5)))
                balls = max(1, balls)
                fours = int(runs * np.random.uniform(0.05, 0.15))
                sixes = int(runs * np.random.uniform(0.03, 0.10))
                dismissed = np.random.random() < 0.78
                dismissal = np.random.choice(
                    ["bowled", "caught", "lbw", "run out", "stumped", "not out"],
                    p=[0.20, 0.42, 0.10, 0.07, 0.04, 0.17]
                ) if dismissed else "not out"
            else:
                runs = max(0, int(np.random.normal(8, 8)))
                balls = max(runs, int(runs / 1.2 + np.random.randint(0, 3)))
                balls = max(1, balls)
                fours = int(runs * 0.08)
                sixes = int(runs * 0.05)
                dismissed = np.random.random() < 0.85
                dismissal = np.random.choice(["bowled", "caught", "not out"], p=[0.35, 0.45, 0.20]) if dismissed else "not out"

            # Bowling stats
            if role in ["Bowler", "All-Rounder"]:
                overs = round(np.random.choice([2, 2, 3, 3, 4, 4, 4], p=[0.05, 0.10, 0.15, 0.15, 0.25, 0.20, 0.10]), 0)
                wickets = int(np.random.poisson(profile["wkts_avg"]))
                wickets = min(wickets, 5)
                runs_given = int(overs * np.random.normal(8, 1.5))
                runs_given = max(0, runs_given)
                maidens = 1 if (runs_given < overs * 4) else 0
            else:
                overs = 0
                wickets = 0
                runs_given = 0
                maidens = 0

            records.append({
                "match_id": match["match_id"],
                "season": season,
                "tournament": match["tournament"],
                "format": "T20",
                "date": match["date"],
                "venue": match["venue"],
                "player": player_name,
                "team": team,
                "opponent": match["team2"] if match["team1"] == team else match["team1"],
                "role": role,
                "bat_runs": runs,
                "bat_balls": balls,
                "bat_fours": fours,
                "bat_sixes": sixes,
                "bat_dismissal": dismissal,
                "bowl_overs": overs,
                "bowl_wickets": wickets,
                "bowl_runs": runs_given,
                "bowl_maidens": maidens,
                "match_winner": match["winner"],
                "player_won": 1 if match["winner"] == team else 0,
            })

    df = pd.DataFrame(records)
    return df


# ─────────────────────────────────────────────
# BADMINTON DATASET
# ─────────────────────────────────────────────

BWF_TOURNAMENTS = [
    "BWF World Championships",
    "All England Open",
    "Indonesia Open",
    "All India Open",
    "China Open",
    "Japan Open",
    "Korea Open",
    "Malaysia Open",
    "French Open",
    "Denmark Open",
    "India Open",
    "Thailand Open",
    "Singapore Open",
    "Swiss Open",
    "Syed Modi International",
    "Thomas Cup",
    "Uber Cup",
    "Sudirman Cup",
    "Asian Championships",
    "Commonwealth Games",
    "Asian Games",
    "Olympics",
    "BWF World Tour Finals",
]

CATEGORIES = ["Men's Singles", "Women's Singles", "Men's Doubles", "Women's Doubles", "Mixed Doubles"]

COUNTRIES = ["India", "China", "Japan", "South Korea", "Indonesia", "Malaysia", "Thailand", "Denmark", "Spain", "Taiwan"]

# Real-ish player profiles
BADMINTON_PLAYERS = [
    # India
    {"name": "PV Sindhu",         "country": "India",      "category": "Women's Singles",  "peak_rank": 2,  "win_rate": 0.72},
    {"name": "Saina Nehwal",      "country": "India",      "category": "Women's Singles",  "peak_rank": 1,  "win_rate": 0.68},
    {"name": "Kidambi Srikanth",  "country": "India",      "category": "Men's Singles",    "peak_rank": 1,  "win_rate": 0.65},
    {"name": "HS Prannoy",        "country": "India",      "category": "Men's Singles",    "peak_rank": 8,  "win_rate": 0.60},
    {"name": "Lakshya Sen",       "country": "India",      "category": "Men's Singles",    "peak_rank": 6,  "win_rate": 0.62},
    {"name": "Satwiksairaj Rankireddy","country":"India",  "category": "Men's Doubles",    "peak_rank": 1,  "win_rate": 0.72},
    {"name": "Chirag Shetty",     "country": "India",      "category": "Men's Doubles",    "peak_rank": 1,  "win_rate": 0.72},
    {"name": "Ashwini Ponnappa",  "country": "India",      "category": "Mixed Doubles",    "peak_rank": 14, "win_rate": 0.55},
    {"name": "Tanisha Crasto",    "country": "India",      "category": "Women's Doubles",  "peak_rank": 12, "win_rate": 0.54},
    # China
    {"name": "Lin Dan",           "country": "China",      "category": "Men's Singles",    "peak_rank": 1,  "win_rate": 0.85},
    {"name": "Chen Long",         "country": "China",      "category": "Men's Singles",    "peak_rank": 1,  "win_rate": 0.78},
    {"name": "Viktor Axelsen",    "country": "Denmark",    "category": "Men's Singles",    "peak_rank": 1,  "win_rate": 0.82},
    {"name": "Kento Momota",      "country": "Japan",      "category": "Men's Singles",    "peak_rank": 1,  "win_rate": 0.80},
    {"name": "Carolina Marin",    "country": "Spain",      "category": "Women's Singles",  "peak_rank": 1,  "win_rate": 0.79},
    {"name": "Tai Tzu-Ying",      "country": "Taiwan",     "category": "Women's Singles",  "peak_rank": 1,  "win_rate": 0.81},
    {"name": "Nozomi Okuhara",    "country": "Japan",      "category": "Women's Singles",  "peak_rank": 1,  "win_rate": 0.73},
    {"name": "Akane Yamaguchi",   "country": "Japan",      "category": "Women's Singles",  "peak_rank": 1,  "win_rate": 0.76},
    {"name": "Kevin Sanjaya",     "country": "Indonesia",  "category": "Men's Doubles",    "peak_rank": 1,  "win_rate": 0.80},
    {"name": "Marcus Gideon",     "country": "Indonesia",  "category": "Men's Doubles",    "peak_rank": 1,  "win_rate": 0.80},
    {"name": "Yuta Watanabe",     "country": "Japan",      "category": "Mixed Doubles",    "peak_rank": 3,  "win_rate": 0.69},
    {"name": "Hiroyuki Endo",     "country": "Japan",      "category": "Men's Doubles",    "peak_rank": 5,  "win_rate": 0.66},
    {"name": "Zheng Siwei",       "country": "China",      "category": "Mixed Doubles",    "peak_rank": 1,  "win_rate": 0.82},
    {"name": "Huang Yaqiong",     "country": "China",      "category": "Mixed Doubles",    "peak_rank": 1,  "win_rate": 0.82},
]

TOURNAMENT_PRESTIGE = {
    "Olympics": 5,
    "BWF World Championships": 4,
    "Thomas Cup": 4,
    "Uber Cup": 4,
    "Sudirman Cup": 4,
    "Asian Games": 3,
    "Commonwealth Games": 3,
    "All England Open": 3,
    "Indonesia Open": 3,
    "Asian Championships": 3,
    "India Open": 2,
    "All India Open": 2,
    "China Open": 2,
    "Japan Open": 2,
    "Korea Open": 2,
    "Malaysia Open": 2,
    "French Open": 2,
    "Denmark Open": 2,
    "Thailand Open": 2,
    "Singapore Open": 2,
    "Swiss Open": 2,
    "Syed Modi International": 1,
    "BWF World Tour Finals": 3,
}

ROUND_ORDER = ["R64", "R32", "R16", "QF", "SF", "F"]
ROUND_LABEL = {
    "R64": "Round of 64", "R32": "Round of 32", "R16": "Round of 16",
    "QF": "Quarterfinal", "SF": "Semifinal", "F": "Final"
}

MEDAL_FOR_RESULT = {
    "Gold": "Gold",
    "Silver": "Silver",
    "Bronze": "Bronze",
    None: None
}


def generate_badminton_results():
    records = []
    match_id = 1

    years = list(range(2010, 2024))

    for player in BADMINTON_PLAYERS:
        for year in years:
            # Not all players participate in all years (career span)
            name = player["name"]

            # Simulate career window
            if name in ["Lin Dan"] and year > 2020:
                continue
            if name in ["Saina Nehwal"] and year > 2022:
                continue
            if name in ["Lakshya Sen", "Satwiksairaj Rankireddy", "Chirag Shetty", "Tanisha Crasto"] and year < 2018:
                continue

            # Pick tournaments this player enters
            eligible_tournaments = [t for t in BWF_TOURNAMENTS
                                     if t not in ["Thomas Cup", "Uber Cup", "Sudirman Cup"]]
            team_events = ["Thomas Cup", "Uber Cup", "Sudirman Cup"]

            entered = np.random.choice(eligible_tournaments,
                                       size=np.random.randint(5, 12),
                                       replace=False).tolist()

            # Add team events occasionally
            for te in team_events:
                if np.random.random() < 0.4:
                    if te == "Thomas Cup" and player["category"] in ["Men's Singles", "Men's Doubles"]:
                        entered.append(te)
                    elif te == "Uber Cup" and player["category"] in ["Women's Singles", "Women's Doubles"]:
                        entered.append(te)
                    elif te == "Sudirman Cup":
                        entered.append(te)

            for tournament in entered:
                prestige = TOURNAMENT_PRESTIGE.get(tournament, 2)

                # Determine how far player goes
                max_round_idx = len(ROUND_ORDER) - 1
                win_rate_adj = player["win_rate"] + (prestige - 2) * 0.02
                win_rate_adj = min(0.9, max(0.3, win_rate_adj))

                # Simulate rounds
                current_round = 0
                exit_round = 0
                for r_idx in range(len(ROUND_ORDER)):
                    if np.random.random() < win_rate_adj:
                        exit_round = r_idx
                    else:
                        break
                    if r_idx == max_round_idx:
                        break

                round_reached = ROUND_ORDER[exit_round]

                # Determine medal/result
                if round_reached == "F":
                    result = np.random.choice(["Gold", "Silver"])
                    sets_won_total = exit_round + 1
                    sets_lost_total = exit_round
                elif round_reached == "SF":
                    result = "Bronze" if tournament in ["Olympics", "BWF World Championships",
                                                         "Asian Games", "Commonwealth Games",
                                                         "Asian Championships"] else "SF"
                    sets_won_total = exit_round
                    sets_lost_total = exit_round
                else:
                    result = round_reached
                    sets_won_total = exit_round
                    sets_lost_total = max(0, exit_round - 1)

                # Compute scores
                match_wins = exit_round + 1
                match_losses = 1 if exit_round < max_round_idx else 0
                total_matches = match_wins + match_losses

                records.append({
                    "match_id": match_id,
                    "year": year,
                    "tournament": tournament,
                    "player": name,
                    "country": player["country"],
                    "category": player["category"],
                    "round_reached": round_reached,
                    "round_reached_full": ROUND_LABEL[round_reached],
                    "result": result,
                    "is_gold": 1 if result == "Gold" else 0,
                    "is_silver": 1 if result == "Silver" else 0,
                    "is_bronze": 1 if result == "Bronze" else 0,
                    "is_medal": 1 if result in ["Gold", "Silver", "Bronze"] else 0,
                    "is_title": 1 if result == "Gold" else 0,
                    "match_wins": match_wins,
                    "match_losses": match_losses,
                    "total_matches": total_matches,
                    "sets_won": sets_won_total,
                    "sets_lost": sets_lost_total,
                    "tournament_prestige": prestige,
                    "is_team_event": 1 if tournament in ["Thomas Cup", "Uber Cup", "Sudirman Cup"] else 0,
                })
                match_id += 1

    df = pd.DataFrame(records)
    return df


# ─────────────────────────────────────────────
# INTERNATIONAL CRICKET (ODI / T20I)
# ─────────────────────────────────────────────

INTL_TEAMS = [
    "India", "Australia", "England", "South Africa",
    "New Zealand", "Pakistan", "Sri Lanka", "West Indies",
    "Bangladesh", "Afghanistan"
]

INTL_VENUES = [
    "Narendra Modi Stadium, Ahmedabad",
    "Eden Gardens, Kolkata",
    "Wankhede Stadium, Mumbai",
    "M. A. Chidambaram Stadium, Chennai",
    "Melbourne Cricket Ground, Melbourne",
    "Sydney Cricket Ground, Sydney",
    "Lord's Cricket Ground, London",
    "The Oval, London",
    "Headingley Stadium, Leeds",
    "SuperSport Park, Centurion",
    "Newlands, Cape Town",
    "National Stadium, Karachi",
    "Gaddafi Stadium, Lahore",
    "Rangiri Dambulla International Stadium, Dambulla",
    "R.Premadasa Stadium, Colombo",
    "Shere Bangla National Stadium, Dhaka",
    "Harare Sports Club, Harare",
    "Sharjah Cricket Stadium, Sharjah",
    "Dubai International Cricket Stadium, Dubai",
]

INTL_TOURNAMENTS = [
    "ICC ODI World Cup", "ICC T20 World Cup", "ICC Champions Trophy",
    "Asia Cup", "ICC Test Championship", "Bilateral Series"
]

INTL_TEAM_WIN_RATES = {
    "India": 0.62, "Australia": 0.64, "England": 0.58,
    "South Africa": 0.56, "New Zealand": 0.55, "Pakistan": 0.54,
    "Sri Lanka": 0.48, "West Indies": 0.46, "Bangladesh": 0.42,
    "Afghanistan": 0.40,
}

INTL_PLAYERS = {
    # India
    "Virat Kohli (Intl)":   {"team": "India", "role": "Batsman",    "avg_odi": 58, "avg_t20": 52, "sr_odi": 93, "sr_t20": 137, "wkts_avg": 0},
    "Rohit Sharma (Intl)":  {"team": "India", "role": "Batsman",    "avg_odi": 49, "avg_t20": 32, "sr_odi": 89, "sr_t20": 140, "wkts_avg": 0},
    "Shubman Gill (Intl)":  {"team": "India", "role": "Batsman",    "avg_odi": 45, "avg_t20": 35, "sr_odi": 90, "sr_t20": 145, "wkts_avg": 0},
    "Jasprit Bumrah (Intl)":{"team": "India", "role": "Bowler",     "avg_odi": 25, "avg_t20": 20, "sr_odi": 100,"sr_t20": 100, "wkts_avg": 1.6},
    "Mohammed Shami (Intl)":{"team": "India", "role": "Bowler",     "avg_odi": 27, "avg_t20": 24, "sr_odi": 100,"sr_t20": 100, "wkts_avg": 1.5},
    "Hardik Pandya (Intl)": {"team": "India", "role": "All-Rounder","avg_odi": 30, "avg_t20": 26, "sr_odi": 115,"sr_t20": 148, "wkts_avg": 0.9},
    # Australia
    "David Warner (Intl)":  {"team": "Australia", "role": "Batsman", "avg_odi": 46, "avg_t20": 36, "sr_odi": 97, "sr_t20": 142, "wkts_avg": 0},
    "Steve Smith (Intl)":   {"team": "Australia", "role": "Batsman", "avg_odi": 43, "avg_t20": 27, "sr_odi": 87, "sr_t20": 127, "wkts_avg": 0},
    "Pat Cummins (Intl)":   {"team": "Australia", "role": "Bowler",  "avg_odi": 30, "avg_t20": 26, "sr_odi": 100,"sr_t20": 100, "wkts_avg": 1.5},
    "Mitchell Starc (Intl)":{"team": "Australia", "role": "Bowler",  "avg_odi": 26, "avg_t20": 23, "sr_odi": 100,"sr_t20": 100, "wkts_avg": 1.7},
    # England
    "Joe Root (Intl)":      {"team": "England", "role": "Batsman",   "avg_odi": 46, "avg_t20": 28, "sr_odi": 90, "sr_t20": 128, "wkts_avg": 0},
    "Jos Buttler (Intl)":   {"team": "England", "role": "Batsman",   "avg_odi": 41, "avg_t20": 36, "sr_odi": 107,"sr_t20": 145, "wkts_avg": 0},
    "Ben Stokes (Intl)":    {"team": "England", "role": "All-Rounder","avg_odi": 38, "avg_t20": 25, "sr_odi": 103,"sr_t20": 136, "wkts_avg": 0.8},
    # Pakistan
    "Babar Azam (Intl)":    {"team": "Pakistan", "role": "Batsman",  "avg_odi": 56, "avg_t20": 44, "sr_odi": 89, "sr_t20": 130, "wkts_avg": 0},
    "Shaheen Afridi (Intl)":{"team": "Pakistan", "role": "Bowler",   "avg_odi": 27, "avg_t20": 22, "sr_odi": 100,"sr_t20": 100, "wkts_avg": 1.6},
}

def generate_international_matches():
    records = []
    match_id = 5001
    years = list(range(2010, 2024))
    formats = ["ODI", "T20I"]

    for year in years:
        for fmt in formats:
            # Generate ~40 matches per format per year across all teams
            for _ in range(40):
                teams_sample = np.random.choice(INTL_TEAMS, 2, replace=False)
                team1, team2 = teams_sample[0], teams_sample[1]

                tournament = np.random.choice(
                    INTL_TOURNAMENTS,
                    p=[0.08, 0.08, 0.04, 0.05, 0.05, 0.70]
                )
                venue = np.random.choice(INTL_VENUES)
                month = np.random.randint(1, 13)
                day = np.random.randint(1, 28)
                date = f"{year}-{month:02d}-{day:02d}"

                toss_winner = np.random.choice([team1, team2])
                toss_decision = np.random.choice(["bat", "field"], p=[0.45, 0.55])

                if fmt == "ODI":
                    t1_score = int(np.random.normal(265, 35))
                    t1_score = max(130, min(380, t1_score))
                    t1_overs = 50.0
                else:
                    t1_score = int(np.random.normal(162, 22))
                    t1_score = max(90, min(230, t1_score))
                    t1_overs = 20.0

                t1_wickets = int(np.random.randint(3, 11))

                wr1 = INTL_TEAM_WIN_RATES.get(team1, 0.5)
                t1_wins = np.random.random() < wr1

                if t1_wins:
                    t2_score = int(t1_score - np.random.randint(5, 60))
                    t2_score = max(80, t2_score)
                    t2_wickets = int(np.random.randint(5, 11))
                    winner = team1
                    margin = f"{t1_score - t2_score} runs"
                    result_type = "runs"
                else:
                    t2_score = int(t1_score + np.random.randint(1, 30))
                    t2_wickets = int(np.random.randint(1, 8))
                    winner = team2
                    margin = f"{10 - t2_wickets} wickets"
                    result_type = "wickets"

                records.append({
                    "match_id": match_id,
                    "season": year,
                    "tournament": tournament,
                    "format": fmt,
                    "date": date,
                    "venue": venue,
                    "city": venue.split(",")[-1].strip(),
                    "team1": team1,
                    "team2": team2,
                    "toss_winner": toss_winner,
                    "toss_decision": toss_decision,
                    "team1_score": t1_score,
                    "team1_wickets": t1_wickets,
                    "team1_overs": t1_overs,
                    "team2_score": t2_score,
                    "team2_wickets": t2_wickets,
                    "team2_overs": t1_overs,
                    "winner": winner,
                    "margin": margin,
                    "result_type": result_type,
                    "player_of_match": np.random.choice(list(INTL_PLAYERS.keys())),
                })
                match_id += 1

    df = pd.DataFrame(records)
    return df


def generate_intl_player_stats(intl_matches_df):
    records = []
    for player_name, profile in INTL_PLAYERS.items():
        team = profile["team"]
        role = profile["role"]

        team_matches = intl_matches_df[
            (intl_matches_df["team1"] == team) | (intl_matches_df["team2"] == team)
        ].copy()

        for _, match in team_matches.iterrows():
            fmt = match["format"]
            fmt_key = "t20" if fmt == "T20I" else fmt.lower()
            avg = profile[f"avg_{fmt_key}"]
            sr = profile[f"sr_{fmt_key}"]

            if np.random.random() < 0.15:  # 15% chance didn't play / DNB
                continue

            if role in ["Batsman", "All-Rounder"]:
                runs = max(0, int(np.random.normal(avg * 0.7, avg * 0.4)))
                balls = max(runs, int(runs / (sr / 100) + np.random.randint(0, 8)))
                balls = max(1, balls)
                fours = int(runs * np.random.uniform(0.06, 0.16))
                sixes = int(runs * np.random.uniform(0.02, 0.08))
                dismissed = np.random.random() < 0.78
                dismissal = np.random.choice(
                    ["bowled", "caught", "lbw", "run out", "stumped", "not out"],
                    p=[0.18, 0.44, 0.12, 0.06, 0.03, 0.17]
                ) if dismissed else "not out"
            else:
                runs = max(0, int(np.random.normal(10, 12)))
                balls = max(runs, int(runs / 1.0 + 5))
                balls = max(1, balls)
                fours = int(runs * 0.07)
                sixes = int(runs * 0.04)
                dismissed = np.random.random() < 0.85
                dismissal = np.random.choice(["bowled", "caught", "not out"], p=[0.35, 0.45, 0.20]) if dismissed else "not out"

            if role in ["Bowler", "All-Rounder"]:
                if fmt == "ODI":
                    overs = round(np.random.choice([5, 7, 8, 9, 10], p=[0.10, 0.20, 0.30, 0.25, 0.15]), 0)
                else:
                    overs = round(np.random.choice([2, 3, 4], p=[0.15, 0.30, 0.55]), 0)
                wickets = int(np.random.poisson(profile["wkts_avg"]))
                wickets = min(wickets, 5 if fmt == "ODI" else 4)
                runs_given = int(overs * np.random.normal(6.5 if fmt == "ODI" else 8.0, 1.5))
                runs_given = max(0, runs_given)
                maidens = 1 if (fmt == "ODI" and runs_given < overs * 4) else 0
            else:
                overs, wickets, runs_given, maidens = 0, 0, 0, 0

            records.append({
                "match_id": match["match_id"],
                "season": match["season"],
                "tournament": match["tournament"],
                "format": fmt,
                "date": match["date"],
                "venue": match["venue"],
                "player": player_name,
                "team": team,
                "opponent": match["team2"] if match["team1"] == team else match["team1"],
                "role": role,
                "bat_runs": runs,
                "bat_balls": balls,
                "bat_fours": fours,
                "bat_sixes": sixes,
                "bat_dismissal": dismissal,
                "bowl_overs": overs,
                "bowl_wickets": wickets,
                "bowl_runs": runs_given,
                "bowl_maidens": maidens,
                "match_winner": match["winner"],
                "player_won": 1 if match["winner"] == team else 0,
            })

    return pd.DataFrame(records)


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(__file__), "raw")
    os.makedirs(out_dir, exist_ok=True)

    print("Generating IPL match data...")
    ipl_matches = generate_ipl_matches()
    ipl_matches.to_csv(os.path.join(out_dir, "ipl_matches.csv"), index=False)
    print(f"  IPL matches: {len(ipl_matches)} records")

    print("Generating IPL player stats...")
    ipl_players = generate_player_stats(ipl_matches)
    ipl_players.to_csv(os.path.join(out_dir, "ipl_player_stats.csv"), index=False)
    print(f"  IPL player stats: {len(ipl_players)} records")

    print("Generating International matches...")
    intl_matches = generate_international_matches()
    intl_matches.to_csv(os.path.join(out_dir, "international_matches.csv"), index=False)
    print(f"  International matches: {len(intl_matches)} records")

    print("Generating International player stats...")
    intl_players = generate_intl_player_stats(intl_matches)
    intl_players.to_csv(os.path.join(out_dir, "international_player_stats.csv"), index=False)
    print(f"  International player stats: {len(intl_players)} records")

    print("Generating Badminton results...")
    badminton = generate_badminton_results()
    badminton.to_csv(os.path.join(out_dir, "badminton_results.csv"), index=False)
    print(f"  Badminton results: {len(badminton)} records")

    # Combined cricket for ML
    all_matches = pd.concat([ipl_matches, intl_matches], ignore_index=True)
    all_matches.to_csv(os.path.join(out_dir, "all_cricket_matches.csv"), index=False)
    print(f"  Combined cricket matches: {len(all_matches)} records")

    print("\nDataset summary:")
    total = len(ipl_matches) + len(ipl_players) + len(intl_matches) + len(intl_players) + len(badminton)
    print(f"  Total records across all datasets: {total}")
    print("Done.")
