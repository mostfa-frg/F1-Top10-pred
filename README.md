# 🏎️ F1 Race Position Predictor

A machine learning project that predicts whether a Formula 1 driver will finish in the **Top 10** of a race, trained on historical data from 1950 to 2023 and evaluated on the full **2024 season**.

---

## 📌 Problem Statement

Binary classification task:

> Given pre-race and in-race features, predict if a driver finishes in the **Top 10** (1) or not (0).

The model is trained on all seasons prior to 2024 and tested on the 2024 F1 season, making it a true **temporal out-of-sample evaluation**.

---

## 📂 Dataset

**Source:** [Formula 1 World Championship (1950–2020) — Ergast API](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020) via `kagglehub`

The dataset is composed of 13 interconnected CSV files:

| File | Description |
|---|---|
| `races.csv` | Race schedule and metadata |
| `results.csv` | Race finish positions |
| `circuits.csv` | Circuit info (lat, lng, alt) |
| `drivers.csv` | Driver details (DOB, nationality) |
| `constructors.csv` | Team info |
| `driver_standings.csv` | Championship points per race |
| `constructor_standings.csv` | Constructor championship standings |
| `constructor_results.csv` | Constructor race results |
| `qualifying.csv` | Q1/Q2/Q3 lap times |
| `lap_times.csv` | Per-lap telemetry |
| `pit_stops.csv` | Pit stop data |
| `status.csv` | Finish status (e.g. retired, accident) |
| `seasons.csv` | Season metadata |

---

## ⚙️ Feature Engineering

### Qualifying Times
- Q1, Q2, Q3 converted from `m:ss.sss` string format to seconds
- Binary flags: `reached_q2`, `reached_q3`
- Missing rounds penalized with `worst_time + 5s`

### Lap Time Cleaning
- Safety car laps removed using **IQR filtering** (2.5× IQR per race)
- Aggregated to: `avg_lap_ms`, `min_lap_ms`, `lap_consistency` (CV)

### Pit Stops
- Aggregated per driver per race: stop count, average duration

### Driver Age
- Computed from DOB and race date: `driver_age` in years

### Categorical Encoding
- Circuit country, driver nationality, and constructor nationality → `LabelEncoder`

### Final Feature Set (28 features)

| Category | Features |
|---|---|
| Qualifying | `grid`, `qualifying_position`, `q1`, `q2`, `q3`, `reached_q2`, `reached_q3` |
| Circuit | `country`, `lat`, `lng`, `alt`, `round` |
| Driver | `driver_age`, `nationality_x` |
| Constructor | `nationality_y` |
| Driver Standings | `driver_standings_points`, `position_y`, `wins_x` |
| Constructor Standings | `constructor_standings_points`, `position`, `wins_y` |
| Race Performance | `laps`, `avg_lap_ms`, `min_lap_ms` |
| Pit Stops | `stop`, `pit_duration`, `pit_milliseconds` |

---

## 🔀 Train / Test Split

| Set | Seasons | Purpose |
|---|---|---|
| Train | 1950 – 2023 | Model fitting |
| Test | 2024 | Out-of-sample evaluation |

A `Pipeline` with **Median Imputation** + **Standard Scaling** is applied before model training.

---

## 🤖 Models Compared

15 classifiers are trained and evaluated:

- Extra Trees
- XGBoost
- LightGBM
- CatBoost
- Random Forest
- Hist Gradient Boosting
- Gradient Boosting
- AdaBoost
- Decision Tree
- Logistic Regression
- SVC (RBF kernel)
- K-Nearest Neighbors
- Naive Bayes
- Voting Classifier (ET + XGB + LGBM, soft voting)
- Stacking Classifier (RF + XGB + LGBM → Logistic Regression)

---

## 📊 Evaluation Metrics

Each model is scored on both train and test sets:

- Accuracy
- Precision (weighted)
- Recall (weighted)
- F1 Score (weighted)
- Balanced Accuracy

Results are saved to `model_eval.csv` and `model_display.csv`.

---

## 📈 Visualizations

- Train vs. Test Accuracy bar chart (all models)
- F1 Score and Balanced Accuracy comparison
- Race-by-race prediction accuracy for the 2024 season
- Feature importance chart for the best model

---

## 🥇 Results

The best-performing model is selected by **Test Accuracy** and used to generate race-level predictions across the full 2024 season.

A per-race breakdown is printed showing:
- Number of drivers
- Correct predictions
- Accuracy per Grand Prix
- Season average accuracy

---

## 🛠️ Tech Stack

| Library | Use |
|---|---|
| `pandas`, `numpy` | Data loading, merging, feature engineering |
| `scikit-learn` | Preprocessing, pipelines, classifiers, metrics |
| `xgboost` | XGBoost classifier |
| `lightgbm` | LightGBM classifier |
| `catboost` | CatBoost classifier |
| `matplotlib`, `seaborn` | Visualization |
| `ydata_profiling` | Automated EDA report |
| `kagglehub` | Dataset download |

---

## 🚀 How to Run

1. Install dependencies:

```bash
pip install pandas numpy scikit-learn xgboost lightgbm catboost matplotlib seaborn ydata-profiling kagglehub
```

2. Open and run the notebook:

```bash
jupyter notebook F1_Race_Pred.ipynb
```

The dataset is downloaded automatically via `kagglehub` on first run.

---

## 📁 Output Files

| File | Description |
|---|---|
| `model_eval.csv` | Full evaluation metrics for all models |
| `model_display.csv` | Rounded display metrics (accuracy, F1, balanced accuracy) |
| `campaign_analysis_report.html` | Automated EDA profiling report |

