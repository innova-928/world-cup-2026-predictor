# Predicting 2026 FIFA World Cup Match Outcomes

## Model 1: Bayesian Modeling, aligned with the partner MLP

Model 1 is **Bayesian multinomial logistic regression** with a Gaussian Laplace posterior approximation. Model 2 is the partner's **MLP**, reproduced from an unchanged copy of `wc_mlp.py`. Both estimate Team 1 win / draw / Team 2 win using the same 21 pre-match features and the same chronological splits.

This is a **retrospective rolling pre-match evaluation**, developed after the tournament. Earlier results update the features for later games; fitted model weights remain fixed during the test tournament. The target includes extra time when played and excludes penalty shootouts. A knockout match tied before penalties is therefore labeled a draw. These results are not forecasts published before the tournament.

### Results on the same 104 World Cup matches

| Model | Accuracy | Log loss | Brier | RPS |
|---|---:|---:|---:|---:|
| Elo-only logistic baseline | 64.42% | 0.8513 | 0.4999 | 0.1606 |
| Partner MLP, 5-seed ensemble | 64.42% | 0.8493 | 0.4959 | 0.1583 |
| Bayesian Model 1 | 65.38% | 0.8486 | 0.4948 | 0.1581 |

Log loss, Brier and RPS are lower-is-better. Bayesian Model 1 gets one more match correct than the MLP ensemble; this small observed difference does not establish reliable superiority. Neither model selects a draw by argmax, despite 24 actual draws. The descriptive paired bootstrap RPS interval spans zero; it also assumes independent matches, which is imperfect for a tournament with repeated teams.

### Start here

- [Complete runnable bundle](https://github.com/innova-928/world-cup-2026-predictor/blob/main/world-cup-bayesian-model-1.zip): preserved data, trained models, source, notebook and reports.
- [Bayesian results](reports/MODEL_REPORT.md) and [aligned comparison](reports/COMPARISON.md).
- [Combined results table](reports/table1.csv) and [all metrics](reports/comparison.csv).
- [Method details and limitations](METHOD.md).
- [Walkthrough notebook](notebooks/model_1_bayesian.ipynb).

### Run

Use Python 3.12. From this directory:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
# Source-only checkout: restore checksum-pinned raw files (ZIP already includes them).
.venv\Scripts\python -m src.download
.venv\Scripts\python -m unittest discover -s tests -v
.venv\Scripts\python -m src.train
.venv\Scripts\python -m src.compare
.venv\Scripts\python -m src.predict --team-a France --team-b Japan --date 2026-06-11
```

On macOS/Linux use `.venv/bin/python`. `src.compare` reruns the full unchanged MLP grid and five seeds; no quick mode is used. For predictable runtime, optionally set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` before starting Python. A ZIP user can load the included models without retraining. The prediction example is a hypothetical neutral matchup, using only historical rows before the requested date. `--home` gives Team A home advantage. Dates after the snapshot's last record use stale data, not live updates.

### Shared experiment

| Partition | Dates / selection | Original matches |
|---|---|---:|
| Training | 1990-01-01 through 2021-12-31, all international match types | 27,753 |
| Validation | 2022-01-01 through 2026-06-10, all international match types | 4,598 |
| Final refit | Training + validation | 32,351 |
| Test | 2026 FIFA World Cup, 72 group + 32 knockout matches | 104 |

Features are Elo difference and level, home advantage, both teams' recent goals for/against, points per game, Elo trend, rest and history-window coverage, plus six tournament-type indicators. Elo and form warm up on all earlier records from 1872. The partner's scaler is fitted only on the relevant training partition plus mirrored neutral matches. Model 1 uses that same scaler but counts each original match once in its Bayesian likelihood; mirrored copies are not extra independent evidence.

### Data

1. [International football results](https://github.com/martj42/international_results): match dates, teams, scores, tournament and neutral-venue status; the shared feature and label source.
2. [OpenFootball World Cup JSON](https://github.com/openfootball/worldcup.json): an independent 2026 fixture/score cross-check and group/knockout metadata.

`data/download_manifest.json` pins the exact revisions and SHA256 hashes of the two required inputs, `results.csv` and `worldcup_2026.json`, and their two license files. There are 49,940 scored historical rows in the snapshot through 2026-10-06. Future rows do not change earlier features because the feature pass is chronological. The code requires all 104 test fixtures and final scores to match across sources. No external FIFA ranking table is used; Elo is calculated from the match history.

### Files

- `src/data.py`: checksum checks, shared features, splits, strict World Cup cross-check and dated query features.
- `src/bayesian.py`: priors, categorical likelihood, MAP fit, Laplace approximation and posterior prediction.
- `src/train.py`: validation/final fits, probability intervals, metrics and plots.
- `src/compare.py`: complete partner run and aligned comparisons.
- `src/download.py`: restore the two pinned inputs and their licenses.
- `src/predict.py`: dated hypothetical matchup CLI.
- `partner/wc_mlp.py`: unchanged reference supplied by Hannah Wimpy and Bowen Zhang; see [provenance](partner/README.md).
- `models/`: validation and final Bayesian artifacts, included in the ZIP.
- `reports/`: predictions, uncertainty, coefficients, metrics, diagnostics and comparison tables.
- `tests/`: analytic derivative, symmetry, serialization, chronology, metric, target and data checks.

`reports/table1.csv` is the combined project table. The comparison runner retains the MLP's metrics, predictions, run summary and four diagnostic plots; unused reference report templates are discarded. Model 1 uses Bayesian classification with a Laplace approximation; see METHOD.md for its assumptions and limitations.
