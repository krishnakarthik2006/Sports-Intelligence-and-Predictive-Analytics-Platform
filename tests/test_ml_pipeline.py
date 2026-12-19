import unittest

import pandas as pd

from utils.ml_pipeline import (
    _chronological_split,
    _fit_encoders,
    _prepare_matches,
    _walk_forward_splits,
    build_features,
    historical_team_win_pct,
    historical_venue_bat_first_win_pct,
)
from utils.data_validation import ensure_range


def sample_matches():
    rows = [
        ("2020-01-01", "A", "B", "A", "Ground 1", 1),
        ("2020-01-01", "C", "D", "C", "Ground 1", 0),
        ("2020-01-02", "B", "A", "B", "Ground 1", 0),
        ("2020-01-02", "A", "C", "A", "Ground 2", 1),
        ("2020-01-02", "E", "F", "No Result", "Ground 3", 0),
        ("2020-01-03", "A", "E", "E", "Ground 2", 0),
        ("2020-01-04", "B", "C", "B", "Ground 4", 1),
        ("2020-01-05", "D", "E", "D", "Ground 5", 1),
        ("2020-01-06", "A", "F", "A", "Ground 6", 0),
        ("2020-01-07", "B", "D", "D", "Ground 7", 0),
    ]
    return pd.DataFrame(
        [
            {
                "date": date,
                "format": "T20",
                "team1": team1,
                "team2": team2,
                "winner": winner,
                "venue": venue,
                "batting_first_won": batting_first_won,
                "toss_winner": team1,
                "toss_decision": "bat",
                "season": 2020,
            }
            for date, team1, team2, winner, venue, batting_first_won in rows
        ]
    )


class CricketFeatureHistoryTests(unittest.TestCase):
    def test_features_use_only_earlier_dates_and_ignore_no_results(self):
        X, y, _, _, dates = build_features(sample_matches())

        self.assertEqual(len(X), 9)
        self.assertEqual(len(y), 9)
        self.assertEqual(dates.iloc[1], pd.Timestamp("2020-01-01"))

        # Both Jan 2 matches see Jan 1 history only, never one another's outcomes.
        self.assertEqual(X.loc[2, "team1_hist_win_pct"], 0.0)
        self.assertEqual(X.loc[2, "team2_hist_win_pct"], 1.0)
        self.assertEqual(X.loc[3, "team1_hist_win_pct"], 1.0)
        self.assertEqual(X.loc[3, "team2_hist_win_pct"], 1.0)
        self.assertEqual(X.loc[2, "venue_bat1_win_pct"], 0.5)

        # Jan 3 includes completed Jan 2 results, but not the no-result row.
        self.assertAlmostEqual(X.loc[4, "team1_hist_win_pct"], 2 / 3)
        self.assertEqual(X.loc[4, "venue_bat1_win_pct"], 1.0)

    def test_later_categories_are_unknown_to_training_encoders(self):
        prepared = _prepare_matches(sample_matches())
        train_rows = prepared[prepared["date"] < "2020-01-02"]
        encoders = _fit_encoders(train_rows)

        X, _, _, _, _ = build_features(prepared, encoders=encoders)

        # Team E first appears on Jan 3 in a decisive match.
        self.assertEqual(X.loc[4, "team2_enc"], -1)

    def test_duplicate_match_signatures_fail_explicitly(self):
        matches = sample_matches()
        matches = pd.concat([matches, matches.iloc[[0]]], ignore_index=True)

        with self.assertRaisesRegex(ValueError, "Duplicate match records"):
            _prepare_matches(matches)

    def test_chronological_split_and_walk_forward_keep_dates_disjoint(self):
        matches = sample_matches()
        dates = pd.to_datetime(matches["date"])
        train_mask, test_mask = _chronological_split(dates)

        self.assertLess(dates[train_mask].max(), dates[test_mask].min())

        valid_matches = _prepare_matches(matches)
        folds = _walk_forward_splits(valid_matches["date"], n_splits=3)
        self.assertTrue(folds)
        for train_indices, valid_indices in folds:
            train_dates = valid_matches.iloc[train_indices]["date"]
            valid_dates = valid_matches.iloc[valid_indices]["date"]
            self.assertLess(train_dates.max(), valid_dates.min())

    def test_domain_validation_preserves_large_scores_and_rejects_invalid_values(self):
        scores = pd.DataFrame({"team_score": [0, 600], "batter_runs": [0, 7]})
        ensure_range(scores, "team_score", minimum=0)
        ensure_range(scores, "batter_runs", minimum=0)
        self.assertEqual(scores["team_score"].tolist(), [0, 600])
        self.assertEqual(scores["batter_runs"].tolist(), [0, 7])

        with self.assertRaisesRegex(ValueError, "outside"):
            ensure_range(pd.DataFrame({"wickets": [11]}), "wickets", 0, 10)

    def test_prediction_history_defaults_exclude_selected_season_and_future(self):
        matches = sample_matches()
        cutoff = pd.Timestamp("2020-01-03")

        self.assertAlmostEqual(
            historical_team_win_pct(matches, "A", cutoff, "T20"),
            2 / 3,
        )
        self.assertEqual(
            historical_venue_bat_first_win_pct(matches, "Ground 2", cutoff),
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
