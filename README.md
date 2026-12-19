# 🏆 Sports Intelligence and Predictive Analytics Platform

> **Data Analytics and Visualization (DAV) Project**
> A sports analytics web application covering Cricket, Football, Tennis, and
> Badminton. The active source pipeline covers cricket and one EPL season;
> tennis and badminton pages currently use generated demonstration data.

---

## Quick Start

```bash
# 1. Navigate to the project
cd "C:\Users\KRISHNA KARTHIK\Desktop\sports_analytics"

# 2. Run the preprocessing pipeline (includes ODI processing)
python run_pipeline.py

# 3. Train the ML models
python -c "import pandas as pd; from utils.ml_pipeline import train_models; m=pd.read_csv('data/processed/cricket_matches.csv', parse_dates=['date']); train_models(m)"

# 4. Launch the app
streamlit run app.py
```

Open **http://localhost:8501** in your browser. Streamlit prints a network
address as well; use it only if you intend to access the app from another
device on the same network.

---

## Datasets

The following row counts were measured from the CSV snapshots currently in
`data/real/`. The repository does not include per-file download manifests, so
the configured Kaggle slugs below are leads, not verified provenance for each
local file. Retrieval dates and dataset licenses were not recorded; check the
upstream dataset pages for their terms. The repository MIT license applies to
project code and does not replace separate terms that may apply to source data.

| File | Configured/known source | Local records | Pipeline use |
|---|---|---:|---|
| `matches.csv` | IPL Kaggle config: `patrickb1912/ipl-complete-dataset-20082020` (file-to-source mapping unverified) | 1,095 | IPL match results |
| `deliveries.csv` | Same configured IPL dataset (mapping unverified) | 260,920 | IPL ball-by-ball |
| `ODI_Match_Data.csv` | ODI Kaggle config: `utkarshtomar736/odi-mens-cricket-match-data-2002-2023` (mapping unverified) | 1,265,103 | ODI deliveries; pipeline selects up to 600 recent match IDs |
| `2020-2021.csv` | EPL Kaggle config: `saife245/english-premier-league` (mapping unverified) | 380 | EPL 2020–21 results |
| `IPL_Ball_by_Ball_2008_2022.csv` | No source slug or license recorded | 225,954 | Not loaded by the current pipeline |

`deliveries.csv` is the IPL delivery file used by the pipeline.
`IPL_Ball_by_Ball_2008_2022.csv` is unused and redundant: its 950 match IDs
are all present in `deliveries.csv`, and its 225,954 ball keys match the same
number of rows in that file. Delivery counts and run totals agree for every
match/innings; only three `non_striker` values differ. There is no reason to
combine both exports. The sum across all five files is **1,753,452 rows**, not
unique observations.

The configured download script also lists Kaggle slugs for badminton, ATP, and
WTA, but its normalizers write different filenames from the checked-in
`data/real/` snapshots. The active pipeline does not consume tennis or
badminton source files. Instead, the existing `data/raw/` tennis and badminton
files are generated demonstration data, not recorded match results:

| Generated file in `data/raw/` | Generator | Local records |
|---|---|---:|
| `all_cricket_matches.csv` | `data/generate_datasets.py` | 2,024 |
| `badminton_results.csv` | `data/generate_datasets.py` | 2,454 |
| `ipl_matches.csv` | `data/generate_datasets.py` | 904 |
| `ipl_player_stats.csv` | `data/generate_datasets.py` | 7,066 |
| `international_matches.csv` | `data/generate_datasets.py` | 1,120 |
| `international_player_stats.csv` | `data/generate_datasets.py` | 3,066 |
| `football_matches.csv` | `data/generate_football_tennis.py` | 6,776 |
| `football_player_stats.csv` | `data/generate_football_tennis.py` | 11,898 |
| `tennis_results.csv` | `data/generate_football_tennis.py` | 2,355 |

These are generated demonstration datasets, not real historical records; their
row counts are not evidence of real-world coverage. They have no external
source license or retrieval date.

---

## Project Structure

```
sports_analytics/
│
├── app.py                         ← Main Streamlit app entry point
├── run_pipeline.py                ← Runs the full preprocessing pipeline
├── requirements.txt               ← Python dependencies
├── README.md
│
├── data/
│   ├── real/                      ← Local source CSV snapshots; provenance is incomplete
│   │   ├── matches.csv
│   │   ├── deliveries.csv
│   │   ├── ODI_Match_Data.csv
│   │   ├── 2020-2021.csv
│   │   └── IPL_Ball_by_Ball_2008_2022.csv
│   │
│   ├── processed/                 ← Clean, feature-engineered CSVs (auto-generated)
│   │   ├── cricket_matches.csv
│   │   ├── player_stats.csv
│   │   ├── player_agg.csv
│   │   ├── team_stats.csv
│   │   ├── team_year_stats.csv
│   │   ├── venue_stats.csv
│   │   ├── tournament_stats.csv
│   │   ├── football_matches.csv
│   │   ├── football_team_stats.csv
│   │   ├── football_team_year.csv
│   │   ├── badminton_results.csv
│   │   ├── badminton_player_agg.csv
│   │   ├── badminton_year_stats.csv
│   │   ├── badminton_tournament_stats.csv
│   │   ├── tennis_results.csv
│   │   ├── tennis_player_agg.csv
│   │   ├── tennis_year_stats.csv
│   │   ├── tennis_slam_stats.csv
│   │   └── preprocessing_log.csv
│   │
│   └── raw/                       ← Generated demonstration CSVs (not real match records)
│
├── models/                        ← Trained ML model artefacts (auto-generated)
│   ├── lr_model.pkl               ← Logistic Regression
│   ├── rf_model.pkl               ← Random Forest
│   ├── scaler.pkl                 ← StandardScaler for LR features
│   ├── label_encoders.pkl         ← LabelEncoders for categorical features
│   ├── feature_names.pkl          ← Feature names list
│   └── model_report.json          ← Accuracy, F1, AUC, confusion matrix etc.
│
├── src/                           ← All Streamlit page modules
│   ├── home.py                    ← Home / overview page
│   ├── cricket_teams.py           ← Cricket team analytics
│   ├── cricket_players.py         ← Cricket player analytics
│   ├── cricket_venues.py          ← Venue analytics
│   ├── cricket_tournaments.py     ← Tournament analytics
│   ├── cricket_compare.py         ← Player / team comparison
│   ├── football.py                ← Football (EPL + UCL) analytics
│   ├── tennis.py                  ← Tennis (ATP / WTA) analytics
│   ├── badminton_overview.py      ← Badminton overview & tournaments
│   ├── badminton_players.py       ← Badminton player analytics
│   ├── badminton_compare.py       ← Badminton player comparison
│   ├── eda.py                     ← Exploratory Data Analysis
│   ├── ml_models.py               ← ML model comparison page
│   ├── prediction.py              ← Live match outcome prediction
│   ├── data_pipeline.py           ← Preprocessing documentation page
│   └── libraries.py               ← NumPy / Pandas / Matplotlib / Seaborn demos
│
└── utils/                         ← Backend logic
    ├── data_loader.py             ← Cached CSV loaders (@st.cache_data)
    ├── chart_helpers.py           ← Reusable Plotly chart functions
    ├── ml_pipeline.py             ← ML training, evaluation, prediction
    ├── preprocessing.py           ← Cricket + Badminton preprocessing pipeline
    ├── preprocessing_sports.py    ← Football + Tennis preprocessing pipeline
    ├── real_data_pipeline.py      ← Real data pipeline (IPL + ODI + EPL)
    └── process_odi_subprocess.py  ← ODI processor (runs as separate process)
```

---

## App Pages

| Sidebar Item | Description |
|---|---|
| 🏠 Home | Project overview, KPI cards, season heatmap |
| 🏏 Teams | IPL/ODI team win %, last 10 matches, head-to-head |
| 🏏 Players | Batting/bowling career stats, score distribution, trends |
| 🏟️ Venues | Bat-first vs chase win %, score distribution |
| 🏆 Tournaments | Season champions, tournament W/L breakdown |
| ⚖️ Cricket Compare | Side-by-side player/team comparison with radar chart |
| ⚽ Football | EPL standings, team form, player goals/assists |
| 🎾 Tennis | Generated ATP/WTA-style demonstration results |
| 🏸 Badminton | Generated BWF-style demonstration results |
| 📊 EDA & Insights | 15 analytical questions with charts and conclusions |
| 🤖 ML Models | LR vs RF comparison — accuracy, F1, AUC, ROC, confusion matrix |
| 🔮 Prediction | Live match win probability from trained models |
| 🧪 Data Pipeline | Preprocessing log, feature engineering documentation |
| 📚 Libraries & Viz | NumPy, Pandas, Matplotlib, Seaborn, Plotly demos |

---

## Data Pipeline

```
data/real/  (local source CSV snapshots; source mapping is not fully verified)
     ↓
utils/real_data_pipeline.py        ← IPL matches + deliveries + ODI + EPL
utils/process_odi_subprocess.py    ← ODI ball-by-ball (separate process)
     ↓
data/processed/  (clean, feature-engineered CSVs)
     ↓
utils/ml_pipeline.py               ← Train Logistic Regression + Random Forest
     ↓
models/  (saved .pkl artefacts + model_report.json)
     ↓
streamlit run app.py               ← Interactive dashboard
```

`data/generate_datasets.py` and `data/generate_football_tennis.py` create
synthetic demonstration data used by legacy analytics pages; those files are
not outputs of the active real-data pipeline and should not be described as
historical sports records.

---

## Preprocessing Steps

The pipeline records preprocessing steps in `data/processed/preprocessing_log.csv`.

| Category | Operations |
|---|---|
| **Data Cleaning** | Drop nulls, remove duplicates, fix data types, parse dates |
| **Standardisation** | Unify team name changes (e.g. Delhi Daredevils → Delhi Capitals) |
| **Value handling** | Preserve observed scores and event counts; validate known domains and raise on invalid values instead of clipping |
| **Feature Engineering** | 30+ derived columns — strike rate, economy, win flags, run rate |
| **Aggregation** | Career stats per player, year-wise team stats, venue stats |
| **Merging** | IPL + ODI player stats combined via `pd.concat` |
| **Pivot Tables** | Year × Format win rate, slam winner by year |

Known checks include nonnegative scores/runs/goals, cricket wickets in
`[0,10]`, football possession in `[0,100]`, and badminton wins/losses not
exceeding matches played. No upper cap is imposed on team scores, batter runs,
or goals. These checks cover the currently processed fields; they are not a
complete validation specification for every source column.

---

## Machine Learning

**Problem:** Binary classification — predict which team wins a cricket match.

**Target:** 1 = Team 1 wins, 0 = Team 2 wins

**Features used (team, format, toss, and venue information; prediction is post-toss):**

| Feature | Description |
|---|---|
| `format_enc` | Match format (T20 / ODI / T20I) |
| `toss_winner_is_team1` | Did team1 win the toss? |
| `toss_decision_enc` | Bat or field |
| `team1_enc` / `team2_enc` | Label-encoded team identities |
| `season` | Year of match |
| `team1_hist_win_pct` | Team 1's win rate from matches on earlier calendar dates only |
| `team2_hist_win_pct` | Team 2's win rate from matches on earlier calendar dates only |
| `venue_bat1_win_pct` | Venue's batting-first win rate from earlier calendar dates only |

Matches without a decided winner are excluded. All matches on a calendar date
receive history from earlier dates only; same-day outcomes never update one
another's features. Duplicate match signatures (format, date, venue, and
unordered team pair) cause training to stop with an error instead of placing
copies in separate partitions. Categorical encoders are fitted inside each
training split; categories first appearing later receive an unknown value.
The prediction page also calculates its team and venue defaults using only
matches before the selected season.

The latest 20% of distinct match dates is held out chronologically (so the
number of test rows may differ slightly from 20%). Cross-validation uses
expanding-window, date-grouped walk-forward folds. Scaling is fitted inside
each training fold. This replaces the earlier shuffled split and shuffled
stratified cross-validation; previously reported accuracy figures are not
comparable and should not be used as evidence of model quality.

**Models compared:**

Logistic Regression and Random Forest. Current test metrics are written to
`models/model_report.json` after training; metrics from the former shuffled
split are intentionally not quoted here.

**Latest verified training run** (processed dataset as of this run):

| Model | Test accuracy | Test F1 | Test ROC-AUC | Walk-forward accuracy |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.4926 | 0.3690 | 0.5575 | 0.5418 ± 0.0260 |
| Random Forest | 0.5312 | 0.5325 | 0.5591 | 0.5466 ± 0.0226 |

This run used **1,674 decisive matches**: 1,337 training and 337 test
matches. Training ended on **2022-08-19**; testing began on **2022-08-20**.
These results show only modest discrimination and should not be presented as
strong predictive performance. Retraining overwrites the report and model
artifacts, so the values above describe this run, not every future run.

**Evaluation metrics displayed in app:**
Accuracy · Precision · Recall · F1 · ROC-AUC · Confusion Matrix · Feature Importance · Walk-forward accuracy

Log loss, Brier score, calibration curves, prediction intervals, and SHAP
explanations are not implemented yet. Do not interpret displayed model
probabilities as calibrated confidence estimates.

---

## DAV Requirement Mapping

| College Requirement | Implementation |
|---|---|
| Real-world domain | Sports Analytics — Cricket, Football, Tennis, Badminton |
| ≥ 1,000 records | Multiple local CSVs exceed 1,000 rows; provenance and independence vary by file |
| Data preprocessing | Logged cleaning, type correction, standardisation, and feature engineering |
| Data wrangling | Filtering, groupby, agg, merge, pivot_table, feature engineering |
| EDA | 15 analytical questions with charts and written findings |
| Visualizations | 50+ interactive charts — Plotly, Matplotlib, Seaborn |
| ML Model 1 | Logistic Regression (scikit-learn) |
| ML Model 2 | Random Forest Classifier (scikit-learn) |
| Model comparison | Accuracy, F1, ROC-AUC, Confusion Matrix, chronological walk-forward validation |
| Web interface | Streamlit dashboard — 14 pages, dark theme, fully interactive |
| Prediction results | Live win probability from trained model via `predict_proba()` |

---

## Technology Stack

| Layer | Library / Tool |
|---|---|
| Language | Python 3.10+ |
| Data manipulation | Pandas, NumPy |
| Visualisation | Plotly, Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Web framework | Streamlit |
| Data storage | CSV files |

---

## Dependencies

Install all dependencies with:

```bash
pip install -r requirements.txt
```

```
streamlit>=1.40.0
pandas>=2.0.0
numpy>=1.24.0
plotly>=5.18.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.13.0
```

---

## Notes

- A Streamlit run was observed to raise `UnboundLocalError: cannot access local
  variable 'go'` on the Badminton Compare page. This was caused by a redundant
  function-local Plotly import shadowing the module-level import; that local
  import has been removed. Restart Streamlit after updating the code.

- The `src/` folder contains all Streamlit page modules.
  It is intentionally **not** named `pages/` to prevent Streamlit from
  auto-detecting it as a multi-page app (which would show the default file browser).
  Navigation is handled via `st.session_state` in `app.py`.

- The ODI dataset (160 MB, 1.26M rows) is processed in a **separate subprocess**
  (`utils/process_odi_subprocess.py`) to avoid memory conflicts with IPL
  deliveries already loaded in the main pipeline process.

- All temporary test files (`test_odi.py`, `odi_*.txt`, etc.) in the root
  directory can be safely deleted — they were created during debugging and
  are not part of the app.
