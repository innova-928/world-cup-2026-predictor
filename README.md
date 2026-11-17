# Predicting 2026 FIFA World Cup Match Outcomes

Model 1 is implemented: **Multinomial Logistic Regression**.

Given two national teams, the model estimates the probabilities of a **Team A win, draw, and Team B win after 90 minutes plus stoppage time**. The current scope is **World Cup group-stage matches**, not knockout qualification. Model 2 has not been implemented.

This project was developed after the 2026 World Cup and uses a **retrospective replay of pre-tournament information**. It is not a forecast published before the tournament. All reported metrics come from executed experiments; no target accuracy was assumed in advance.

## Quick start

Python 3.12 is recommended. Open a terminal in the project directory. On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m src.download_data
.venv\Scripts\python -m src.train
.venv\Scripts\python -m src.predict --team-a Argentina --team-b France
.venv\Scripts\python -m unittest discover -s tests -v
```

On macOS/Linux, replace `.venv\Scripts\python` with `.venv/bin/python`. Downloading data requires an internet connection. Training and prediction require no GitHub authorization, API key, or paid service.

The complete ZIP bundle includes the downloaded data and trained model. After installing the dependencies, you can run predictions directly from the extracted project directory. If you clone the source repository, download the data and train the model first.

The Argentina-France example demonstrates an **arbitrary pairing**; it does not claim that this was a scheduled 2026 group-stage match. The model uses frozen pre-tournament team states and is not a live predictor of current team strength.

## Files and outputs

| File | Purpose |
|---|---|
| `src/download_data.py` | Download public data, pin Git revisions, and save SHA256 checksums |
| `src/features.py` | Clean data, normalize team names, and calculate Elo and recent-form features |
| `src/model.py` | Logistic Regression, the only learned model, with consistent A/B swapping |
| `src/train.py` | Train, validate on 2018, test on 2022/2026, and generate plots and reports |
| `src/predict.py` | Command-line predictions for two teams with sufficient historical coverage |
| `notebooks/model_1_walkthrough.ipynb` | Step-by-step project walkthrough |
| `tests/test_pipeline.py` | Tests for temporal leakage, probability consistency, and data quality |
| `data/sources.lock.json` | Pinned source revisions for reproducible downloads |
| `data/download_manifest.json` | Download timestamp, source URLs, file sizes, and checksums |
| `models/logistic_regression.joblib` | Trained model and frozen pre-tournament team states for 2026 |
| `reports/RESULTS.md` | Results summary and usage guide |
| `reports/MODEL_REPORT.md` | Executed metrics, experimental protocol, and limitations |
| `reports/worldcup_2026_predictions.csv` | Three-class probabilities for 72 group-stage matches, without actual results |
| `reports/worldcup_2026_scored.csv` | Predictions compared with actual match results |
| `reports/metrics.json` | Complete metrics, including per-class precision, recall, and F1 |
| `reports/data_audit.json` | Information cutoffs and sample counts for each tournament |

## Data sources and label definitions

1. [martj42/international_results](https://github.com/martj42/international_results): men's senior international results from 1960 up to each tournament's information cutoff are used to compute Elo and recent form. Recorded scores may include extra time but exclude penalty shootouts. These scores are historical inputs and **are not used directly as 90-minute training labels**.
2. [openfootball/worldcup.json](https://github.com/openfootball/worldcup.json): World Cup fixtures and scores from 1986 through 2026. Only group-stage matches with a `group` field are selected. Labels use `score.ft` or the older score-array format. World Cup group-stage matches in this period do not use extra time; knockout matches are explicitly excluded.

Both sources declare CC0 licensing, and their license files are saved with the downloads. These are community-maintained datasets, not certified FIFA feeds. Raw files are preserved as downloaded. All rows belonging to conflicting duplicate results are excluded, and their count is recorded in the audit file. The pinned dataset contains two contradictory results for Tahiti-New Caledonia on February 17, 1974.

Team names are normalized according to the source's historical successor conventions, for example West Germany to Germany, Soviet Union to Russia, and Yugoslavia to Serbia. This is a data-alignment assumption, not a claim that the historical teams represented the same political entity.

## Feature construction

The opening date of each World Cup is an exclusive information cutoff: **matches on or after that date cannot contribute to any feature**. Team states remain frozen throughout the tournament, so predictions for later group matches do not use earlier group-stage results.

| Feature | Definition |
|---|---|
| `elo_diff` | Team A's pre-tournament Elo minus Team B's |
| `form_diff` | Difference in average points over the last five matches: win = 3, draw = 1, loss = 0 |
| `goals_for_diff` | Difference in average goals scored over the last five matches |
| `goals_against_diff` | Difference in average goals conceded over the last five matches |
| `rest_days_diff` | Difference in days since each team's last match at the cutoff, capped at 90 days per team |
| `experience_diff` | Difference in log(1 + number of historical matches) |
| `host_team_diff` | Whether A is a tournament host minus whether B is a host; all three 2026 hosts qualify |

Historical records include each team's home and away matches. Elo starts at 1500, with K = 20 for friendlies and K = 40 for other matches. The nominal home team receives a 100-point adjustment at non-neutral venues. Elo updates for matches on the same date are calculated before being applied together. These constants were fixed before reviewing test results.

`host_team_diff` represents tournament-host status, not a precise stadium-specific home advantage. Venue, travel-distance, and lineup features could be added later but are not included in this version.

## Experimental protocol

1. **1986-2014: training.** Fit StandardScaler and Logistic Regression within the training partition.
2. **2018: validation.** Select the lowest-log-loss value of C from {0.01, 0.1, 1, 10}.
3. **2022: historical test.** Keep the selected parameter fixed, refit on 1986-2018, and evaluate 48 group-stage matches.
4. **2026: final replay.** Keep the parameter fixed, refit on 1986-2022, and generate predictions for 72 group-stage matches using history strictly before June 11, 2026. Score predictions afterward.

Matches are not split randomly. Standardization is not fitted on the full dataset, and parameters are not selected using 2022 or 2026 test metrics. A/B-swapped augmentation occurs only within the training partition. Prediction probabilities are averaged across both orientations so that swapping teams exchanges their win probabilities and preserves the draw probability.

A fixed training-set class-frequency reference is reported to assess whether the model adds predictive value. This is not a second learned model. Log Loss is the primary metric; Accuracy, Macro-F1, per-class recall, and confusion matrices are also reported. Calibration plots are descriptive only, and test data are not used to calibrate probabilities.

## Interpreting the results

Probabilities are not guarantees, and the highest-probability outcome may still have a probability below 50%. Pay particular attention to draw recall. World Cup test samples are small, so a single tournament's accuracy is not evidence of stable performance. The model does not directly estimate championship probabilities.

Load only joblib files generated by this project or obtained from a trusted source. The project contains no account credentials, user passwords, or GitHub tokens.

## Repository and complete bundle

The project is available in the private [world-cup-2026-predictor repository](https://github.com/innova-928/world-cup-2026-predictor). Source code, tests, source-revision records, and reports are included. Raw data and trained models are excluded from ordinary Git tracking by `.gitignore`; rebuild them using the commands above or extract the complete `world-cup-2026-model-1.zip` bundle available in the repository.
