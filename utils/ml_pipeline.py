"""
Machine Learning Pipeline
=========================
Problem:  Predict match winner (binary classification)
          Target: 1 = team1 wins, 0 = team2 wins

Features use only match information available at prediction time and
historical outcomes from earlier calendar dates.

Model 1: Logistic Regression
Model 2: Random Forest Classifier

Outputs saved to models/ directory:
  - lr_model.pkl
  - rf_model.pkl
  - scaler.pkl
  - label_encoders.pkl
  - model_report.json
"""

import os, json, pickle, warnings
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.metrics         import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve,
)
warnings.filterwarnings("ignore")

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR   = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def _prepare_matches(matches_df: pd.DataFrame) -> pd.DataFrame:
    """Validate match identity and keep only matches with a decided winner."""
    required = {
        "date", "format", "team1", "team2", "winner", "venue",
        "batting_first_won", "toss_winner", "toss_decision", "season",
    }
    missing = required.difference(matches_df.columns)
    if missing:
        raise ValueError("Missing required match columns: {}".format(", ".join(sorted(missing))))

    df = matches_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        raise ValueError("Match dates must be valid before building chronological features.")

    decided = df["winner"].eq(df["team1"]) | df["winner"].eq(df["team2"])
    df = df.loc[decided].copy()
    if df.empty:
        raise ValueError("No matches with a decided winner are available for training.")

    team_pair = df.apply(
        lambda row: tuple(sorted((str(row["team1"]), str(row["team2"])))),
        axis=1,
    )
    identity = pd.DataFrame({
        "format": df["format"].astype(str),
        "date": df["date"],
        "venue": df["venue"].astype(str),
        "teams": team_pair,
    })
    if identity.duplicated().any():
        examples = identity.loc[identity.duplicated(keep=False)].head(3).to_dict("records")
        raise ValueError(
            "Duplicate match records found (format/date/venue/team pair): {}".format(examples)
        )

    return df.sort_values("date", kind="mergesort").reset_index(drop=True)


def _fit_encoders(matches_df: pd.DataFrame) -> Dict[str, LabelEncoder]:
    encoders = {
        "le_fmt": LabelEncoder().fit(matches_df["format"].astype(str)),
        "le_team": LabelEncoder().fit(
            pd.concat([matches_df["team1"], matches_df["team2"]]).astype(str)
        ),
        "le_toss": LabelEncoder().fit(
            matches_df["toss_decision"].fillna("field").astype(str)
        ),
    }
    return encoders


def _encode_known(encoder: LabelEncoder, values: pd.Series) -> pd.Series:
    mapping = {value: index for index, value in enumerate(encoder.classes_)}
    return values.astype(str).map(mapping).fillna(-1).astype(int)


def _chronological_split(
    dates: pd.Series,
    test_fraction: float = 0.2,
) -> tuple[pd.Series, pd.Series]:
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")

    unique_dates = pd.Index(pd.to_datetime(dates).unique()).sort_values()
    if len(unique_dates) < 2:
        raise ValueError("At least two distinct match dates are required for a chronological split.")

    split_date_index = int(np.floor(len(unique_dates) * (1 - test_fraction)))
    split_date_index = min(max(split_date_index, 1), len(unique_dates) - 1)
    test_start_date = unique_dates[split_date_index]
    train_mask = pd.to_datetime(dates).reset_index(drop=True) < test_start_date
    return train_mask, ~train_mask


def build_features(
    matches_df: pd.DataFrame,
    encoders: Optional[Dict[str, LabelEncoder]] = None,
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, LabelEncoder], List[str], pd.Series]:
    """
    Build feature matrix X and target y from match-level data.

    Toss features mean predictions are made after the toss.

    Features:
      - format_enc          : encoded match format
      - toss_winner_is_team1: toss winner = team1 (binary)
      - toss_decision_enc   : bat=0, field=1
      - team1_enc           : label-encoded team1
      - team2_enc           : label-encoded team2
      - season              : year of match
      - team1_hist_win_pct  : team1's win % from earlier calendar dates
      - team2_hist_win_pct  : team2's win % from earlier calendar dates
      - venue_bat1_win_pct  : venue's batting-first win % from earlier dates

    Target:
      - winner_binary : 1 if team1 wins, 0 if team2 wins
    """
    df = _prepare_matches(matches_df)

    # ── Target ────────────────────────────────────────────────────────────────
    df["winner_binary"] = (df["winner"] == df["team1"]).astype(int)

    # Build historical features from strictly earlier calendar dates. Matches on
    # the same date do not inform one another because their order is unknown.
    team_wins = {}
    team_played = {}
    venue_wins = {}
    venue_played = {}
    hist_win_pct_t1 = pd.Series(index=df.index, dtype=float)
    hist_win_pct_t2 = pd.Series(index=df.index, dtype=float)
    venue_bat1_win_pct = pd.Series(index=df.index, dtype=float)

    for _, same_date in df.groupby("date", sort=True):
        for idx, row in same_date.iterrows():
            t1, t2, venue = row["team1"], row["team2"], row["venue"]
            p1, p2 = team_played.get(t1, 0), team_played.get(t2, 0)
            hist_win_pct_t1.at[idx] = team_wins.get(t1, 0) / p1 if p1 else 0.5
            hist_win_pct_t2.at[idx] = team_wins.get(t2, 0) / p2 if p2 else 0.5
            venue_count = venue_played.get(venue, 0)
            venue_bat1_win_pct.at[idx] = (
                venue_wins.get(venue, 0) / venue_count if venue_count else 0.5
            )

        for _, row in same_date.iterrows():
            t1, t2, venue = row["team1"], row["team2"], row["venue"]
            team_played[t1] = team_played.get(t1, 0) + 1
            team_played[t2] = team_played.get(t2, 0) + 1
            winner = row["winner"]
            team_wins[winner] = team_wins.get(winner, 0) + 1
            venue_played[venue] = venue_played.get(venue, 0) + 1
            venue_wins[venue] = venue_wins.get(venue, 0) + int(row["batting_first_won"])

    df["team1_hist_win_pct"] = hist_win_pct_t1
    df["team2_hist_win_pct"] = hist_win_pct_t2
    df["venue_bat1_win_pct"] = venue_bat1_win_pct

    # ── Encode categoricals ───────────────────────────────────────────────────
    encoders = _fit_encoders(df) if encoders is None else encoders
    le_fmt, le_team, le_toss = (
        encoders["le_fmt"], encoders["le_team"], encoders["le_toss"]
    )
    df["format_enc"] = _encode_known(le_fmt, df["format"])
    df["team1_enc"] = _encode_known(le_team, df["team1"])
    df["team2_enc"] = _encode_known(le_team, df["team2"])
    df["toss_decision_enc"] = _encode_known(
        le_toss, df["toss_decision"].fillna("field")
    )
    df["toss_winner_is_team1"]= (df["toss_winner"] == df["team1"]).astype(int)

    FEATURES = [
        "format_enc",
        "toss_winner_is_team1",
        "toss_decision_enc",
        "team1_enc",
        "team2_enc",
        "season",
        "team1_hist_win_pct",
        "team2_hist_win_pct",
        "venue_bat1_win_pct",
    ]

    X = df[FEATURES].copy()
    y = df["winner_binary"]

    return X, y, encoders, FEATURES, df["date"].reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train_models(matches_df: pd.DataFrame) -> dict:
    """Train both models, evaluate, save artefacts."""
    print("\n═══ ML PIPELINE — Training ═══")

    prepared = _prepare_matches(matches_df)
    dates = prepared["date"].reset_index(drop=True)
    train_mask, test_mask = _chronological_split(dates)

    encoders = _fit_encoders(prepared.loc[train_mask])
    X, y, encoders, feature_names, dates = build_features(prepared, encoders=encoders)

    print(f"  Dataset size : {len(X)} samples")
    print(f"  Class balance: {y.mean():.3f} (team1 win rate)")
    print(f"  Features     : {feature_names}")
    print(f"  Train dates  : through {dates[train_mask].max().date()}")
    print(f"  Test dates   : from {dates[test_mask].min().date()}")

    # ── Chronological train/test split (all matches on a date stay together) ─
    X_train, X_test = X.loc[train_mask], X.loc[test_mask]
    y_train, y_test = y.loc[train_mask], y.loc[test_mask]
    dates_train = dates.loc[train_mask].reset_index(drop=True)

    # ── Scale features ────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # ── Model 1: Logistic Regression ──────────────────────────────────────────
    print("\n  [Model 1] Logistic Regression …")
    lr = LogisticRegression(
        C=1.0, max_iter=1000, solver="lbfgs", random_state=42
    )
    lr.fit(X_train_sc, y_train)
    lr_pred       = lr.predict(X_test_sc)
    lr_pred_proba = lr.predict_proba(X_test_sc)[:, 1]

    lr_metrics = _evaluate(y_test, lr_pred, lr_pred_proba, "Logistic Regression")

    # Cross-val
    cv_splits = _walk_forward_splits(dates_train, n_splits=5)
    lr_cv = []
    rf_cv = []
    outer_train_positions = np.flatnonzero(train_mask.to_numpy())
    for fold_train, fold_valid in cv_splits:
        fold_global_train = outer_train_positions[fold_train]
        fold_global_valid = outer_train_positions[fold_valid]
        fold_encoders = _fit_encoders(prepared.iloc[fold_global_train])
        fold_X, _, _, _, _ = build_features(prepared, encoders=fold_encoders)
        fold_X_train = fold_X.iloc[fold_global_train]
        fold_X_valid = fold_X.iloc[fold_global_valid]
        fold_y_train = y.iloc[fold_global_train]
        fold_y_valid = y.iloc[fold_global_valid]

        fold_scaler = StandardScaler()
        fold_lr = LogisticRegression(
            C=1.0, max_iter=1000, solver="lbfgs", random_state=42
        )
        fold_lr.fit(
            fold_scaler.fit_transform(fold_X_train),
            fold_y_train,
        )
        lr_cv.append(accuracy_score(
            fold_y_valid,
            fold_lr.predict(fold_scaler.transform(fold_X_valid)),
        ))

        fold_rf = RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_split=10,
            min_samples_leaf=5, random_state=42, n_jobs=-1
        )
        fold_rf.fit(fold_X_train, fold_y_train)
        rf_cv.append(accuracy_score(
            fold_y_valid,
            fold_rf.predict(fold_X_valid),
        ))

    lr_metrics["cv_accuracy_mean"] = round(float(np.mean(lr_cv)), 4)
    lr_metrics["cv_accuracy_std"]  = round(float(np.std(lr_cv)),  4)
    print(f"    CV Accuracy : {np.mean(lr_cv):.4f} ± {np.std(lr_cv):.4f}")

    # Feature importance (coefficients)
    lr_metrics["feature_names"]       = feature_names
    lr_metrics["feature_importances"] = [round(abs(c),4)
                                          for c in lr.coef_[0].tolist()]

    # ROC curve
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_pred_proba)
    lr_metrics["roc_fpr"] = fpr_lr.tolist()
    lr_metrics["roc_tpr"] = tpr_lr.tolist()

    # ── Model 2: Random Forest ────────────────────────────────────────────────
    print("\n  [Model 2] Random Forest …")
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_split=10,
        min_samples_leaf=5,  random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)          # RF doesn't need scaling
    rf_pred       = rf.predict(X_test)
    rf_pred_proba = rf.predict_proba(X_test)[:, 1]

    rf_metrics = _evaluate(y_test, rf_pred, rf_pred_proba, "Random Forest")

    rf_metrics["cv_accuracy_mean"] = round(float(np.mean(rf_cv)), 4)
    rf_metrics["cv_accuracy_std"]  = round(float(np.std(rf_cv)),  4)
    print(f"    CV Accuracy : {np.mean(rf_cv):.4f} ± {np.std(rf_cv):.4f}")

    rf_metrics["feature_names"]       = feature_names
    rf_metrics["feature_importances"] = [round(f,4)
                                          for f in rf.feature_importances_.tolist()]

    fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_pred_proba)
    rf_metrics["roc_fpr"] = fpr_rf.tolist()
    rf_metrics["roc_tpr"] = tpr_rf.tolist()

    # ── Save artefacts ────────────────────────────────────────────────────────
    with open(os.path.join(MODELS_DIR, "lr_model.pkl"),       "wb") as f: pickle.dump(lr, f)
    with open(os.path.join(MODELS_DIR, "rf_model.pkl"),       "wb") as f: pickle.dump(rf, f)
    with open(os.path.join(MODELS_DIR, "scaler.pkl"),         "wb") as f: pickle.dump(scaler, f)
    with open(os.path.join(MODELS_DIR, "label_encoders.pkl"), "wb") as f: pickle.dump(encoders, f)
    with open(os.path.join(MODELS_DIR, "feature_names.pkl"),  "wb") as f: pickle.dump(feature_names, f)

    report = {
        "logistic_regression": lr_metrics,
        "random_forest":       rf_metrics,
        "train_size":          len(X_train),
        "test_size":           len(X_test),
        "feature_names":       feature_names,
        "class_balance":       float(round(y.mean(), 4)),
        "split_method":        "chronological_by_match_date",
        "cv_method":           "expanding_window_walk_forward",
        "train_end_date":      str(dates[train_mask].max().date()),
        "test_start_date":     str(dates[test_mask].min().date()),
    }

    with open(os.path.join(MODELS_DIR, "model_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n  Models saved to {MODELS_DIR}")
    print(f"  LR  — Accuracy: {lr_metrics['accuracy']:.4f}  F1: {lr_metrics['f1']:.4f}  AUC: {lr_metrics['roc_auc']:.4f}")
    print(f"  RF  — Accuracy: {rf_metrics['accuracy']:.4f}  F1: {rf_metrics['f1']:.4f}  AUC: {rf_metrics['roc_auc']:.4f}")

    return report


def _walk_forward_splits(dates: pd.Series, n_splits: int = 5) -> list:
    """Return expanding-window CV indices without splitting calendar dates."""
    unique_dates = pd.Index(pd.to_datetime(dates).unique()).sort_values()
    split_count = min(n_splits, len(unique_dates) - 1)
    if split_count < 2:
        raise ValueError("At least three training dates are required for walk-forward CV.")

    date_splitter = TimeSeriesSplit(n_splits=split_count)
    row_dates = pd.to_datetime(dates).reset_index(drop=True)
    splits = []
    for train_date_idx, valid_date_idx in date_splitter.split(unique_dates):
        train_dates = unique_dates[train_date_idx]
        valid_dates = unique_dates[valid_date_idx]
        train_rows = np.flatnonzero(row_dates.isin(train_dates).to_numpy())
        valid_rows = np.flatnonzero(row_dates.isin(valid_dates).to_numpy())
        splits.append((train_rows, valid_rows))
    return splits


def historical_team_win_pct(
    matches_df: pd.DataFrame,
    team: str,
    before_date,
    format_str: str = "ALL",
) -> float:
    dates = pd.to_datetime(matches_df["date"], errors="coerce")
    history = matches_df.loc[dates < pd.Timestamp(before_date)]
    if format_str != "ALL":
        history = history.loc[history["format"] == format_str]
    decided = history["winner"].eq(history["team1"]) | history["winner"].eq(history["team2"])
    history = history.loc[decided]
    team_matches = history.loc[
        history["team1"].eq(team) | history["team2"].eq(team)
    ]
    if team_matches.empty:
        return 0.5
    return float(team_matches["winner"].eq(team).mean())


def historical_venue_bat_first_win_pct(
    matches_df: pd.DataFrame,
    venue: str,
    before_date,
) -> float:
    dates = pd.to_datetime(matches_df["date"], errors="coerce")
    history = matches_df.loc[
        (dates < pd.Timestamp(before_date)) & matches_df["venue"].eq(venue)
    ]
    decided = history["winner"].eq(history["team1"]) | history["winner"].eq(history["team2"])
    history = history.loc[decided]
    if history.empty:
        return 0.5
    return float(history["batting_first_won"].mean())


def _evaluate(y_true, y_pred, y_prob, name) -> dict:
    cm = confusion_matrix(y_true, y_pred)
    return {
        "model_name": name,
        "accuracy":   round(float(accuracy_score(y_true, y_pred)),   4),
        "precision":  round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall":     round(float(recall_score(y_true, y_pred, zero_division=0)),    4),
        "f1":         round(float(f1_score(y_true, y_pred, zero_division=0)),        4),
        "roc_auc":    round(float(roc_auc_score(y_true, y_prob)),                    4),
        "confusion_matrix": cm.tolist(),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  PREDICTION HELPER
# ══════════════════════════════════════════════════════════════════════════════

def load_artefacts():
    """Load saved models and encoders."""
    with open(os.path.join(MODELS_DIR, "lr_model.pkl"),       "rb") as f: lr     = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "rf_model.pkl"),       "rb") as f: rf     = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "scaler.pkl"),         "rb") as f: scaler = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "label_encoders.pkl"), "rb") as f: enc    = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "feature_names.pkl"),  "rb") as f: feats  = pickle.load(f)
    return lr, rf, scaler, enc, feats


def load_report() -> dict:
    with open(os.path.join(MODELS_DIR, "model_report.json"), "r") as f:
        return json.load(f)


def predict_match(
    team1: str, team2: str,
    format_str: str,
    toss_winner: str,
    toss_decision: str,
    season: int,
    team1_hist_win_pct: float,
    team2_hist_win_pct: float,
    venue_bat1_win_pct: float,
    model_choice: str = "random_forest",
) -> dict:
    """
    Return win probability for team1.

    Parameters mirror the feature set used during training.
    """
    lr, rf, scaler, enc, feats = load_artefacts()

    le_fmt  = enc["le_fmt"]
    le_team = enc["le_team"]
    le_toss = enc["le_toss"]

    def safe_encode(le, val, fallback=-1):
        try:
            return int(le.transform([val])[0])
        except ValueError:
            return fallback

    row = {
        "format_enc":          safe_encode(le_fmt,  format_str),
        "toss_winner_is_team1":1 if toss_winner == team1 else 0,
        "toss_decision_enc":   safe_encode(le_toss, toss_decision),
        "team1_enc":           safe_encode(le_team, team1),
        "team2_enc":           safe_encode(le_team, team2),
        "season":              season,
        "team1_hist_win_pct":  team1_hist_win_pct,
        "team2_hist_win_pct":  team2_hist_win_pct,
        "venue_bat1_win_pct":  venue_bat1_win_pct,
    }

    X_input = pd.DataFrame([row])[feats]

    if model_choice == "logistic_regression":
        X_sc = scaler.transform(X_input)
        prob = float(lr.predict_proba(X_sc)[0][1])
        pred = int(lr.predict(X_sc)[0])
    else:
        prob = float(rf.predict_proba(X_input)[0][1])
        pred = int(rf.predict(X_input)[0])

    return {
        "team1":          team1,
        "team2":          team2,
        "team1_win_prob": round(prob * 100, 1),
        "team2_win_prob": round((1 - prob) * 100, 1),
        "predicted_winner": team1 if pred == 1 else team2,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN — run training
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    matches = pd.read_csv(os.path.join(PROC_DIR, "cricket_matches.csv"),
                          parse_dates=["date"])
    report = train_models(matches)
    print("\n✓ Training complete.")
