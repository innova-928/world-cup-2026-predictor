# Model 1: Executed Results and Usage Guide

Multinomial Logistic Regression is implemented. Model 2 has not been implemented.

## Executed experiments

| Stage | Matches | Accuracy | Macro-F1 | Log Loss | Class-frequency reference Log Loss |
|---|---:|---:|---:|---:|---:|
| 2018 validation | 48 | 60.42% | 0.444 | 0.933 | 1.061 |
| 2022 held-out test | 48 | 43.75% | 0.324 | 1.165 | 1.066 |
| 2026 final replay | 72 | 62.50% | 0.482 | 0.887 | 1.094 |

The final model was trained on 444 World Cup group-stage matches from 1986 through 2022. C = 0.1 was selected using only the 2018 validation set. Features for the 2026 predictions use information strictly before June 11, 2026; 2026 results are used only for final scoring.

**Main finding:** the 2022 Log Loss is worse than the simple class-frequency reference, indicating inconsistent performance across tournaments. In both the 2022 and 2026 tests, the model never assigns the highest probability to a draw, so draw recall is zero. All three outcome probabilities are still exported. This is a reproducible initial model; its 62.5% accuracy on 2026 should not be interpreted as evidence of consistently reliable predictions.

## Getting started

1. Follow the dependency-installation commands in [README.md](../README.md).
2. The complete ZIP bundle includes the trained `models/logistic_regression.joblib` artifact and raw data.
3. Run `python -m src.predict --team-a Argentina --team-b France` from the project directory.
4. Open `notebooks/model_1_walkthrough.ipynb` to explore the data, features, and plots. The notebook is an unexecuted walkthrough; the underlying training, prediction, and test scripts have been run successfully.
5. To retrain, run `python -m src.train`. To download the pinned data again, run `python -m src.download_data`.

## Verification results

- Six unit tests passed, covering time cutoffs, combined home/away history, team-swap consistency, probability normalization, exclusion of conflicting records, and 90-minute group-stage labels.
- SHA256 checksums for all 14 downloaded public data files matched the download manifest.
- Probabilities for all 72 predictions sum to one, and the prediction export contains no actual-score columns.
- The latest historical match used for every tournament is strictly earlier than that tournament's opening date.
- Model loading and command-line prediction were executed successfully.

The data are maintained by the community. This project is a retrospective replay, not a forecast published before the 2026 World Cup. Its scope is limited to World Cup group-stage matches; it does not predict knockout qualification or the tournament winner.
