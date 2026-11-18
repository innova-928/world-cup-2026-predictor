# Predicting 2026 FIFA World Cup Match Outcomes

## Model 1 — Bayesian Multinomial Logistic Regression

This is a fresh, independent implementation under the course category **Bayesian Modeling**. Only the downloaded source data and its provenance were retained from the earlier project. The old estimator, derived features, fitted artifacts, and results are not used by this implementation.

Given two national teams, Model 1 estimates the probabilities of **Team A winning, a draw, and Team B winning** after 90 minutes plus stoppage time in a World Cup group-stage match. It also estimates **90% credible intervals for these probabilities** using a Gaussian approximation to the coefficient posterior.

The project was developed after the tournament. Results are **retrospective, exploratory evaluations**, not predictions published before the 2026 World Cup. Earlier project outcomes for 2022 and 2026 were already viewed. Model 2 is not implemented; a future MLP can independently predict the same target for a course-method comparison.

### Start here

- [Download the complete runnable bundle](https://github.com/innova-928/world-cup-2026-predictor/blob/main/world-cup-bayesian-model-1.zip): source code, preserved raw data, trained models, and reports.
- [Executed results](reports/MODEL_REPORT.md): measured performance, interpretation, and limitations.
- [Model explanation](METHOD.md): likelihood, priors, posterior inference, and feature definitions.
- [Walkthrough notebook](notebooks/model_1_bayesian.ipynb): read the data, load the trained model, inspect uncertainty, and review results.

### Run locally

Use Python 3.12. From this project directory in Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m unittest discover -s tests -v
.venv\Scripts\python -m src.train
.venv\Scripts\python -m src.predict --team-a France --team-b Japan
```

The complete ZIP contains the raw data and trained artifacts. After installing dependencies, prediction works without retraining or network access. For a source-only checkout with missing data, run `python -m src.download` first. That command restores the exact data revisions and verifies SHA256 checksums. On macOS/Linux, use `.venv/bin/python` in place of `.venv\Scripts\python`.

The example pairing is hypothetical, not a claim about the tournament schedule. The default model uses information frozen before June 11, 2026. Use `--year 2018` or `--year 2022` for the corresponding historical model and information cutoff. A/B denote the two selected teams, not home/away status.

### Data sources

| Source | Content | Role |
|---|---|---|
| [International Football Results](https://github.com/martj42/international_results) | Historical men's national-team match dates, scores, teams, and venue indicators | Construct pre-tournament team-strength and recent-form features |
| [OpenFootball World Cup](https://github.com/openfootball/worldcup.json) | World Cup fixtures, groups, and scores | Define supervised group-stage matches and observed outcomes |

These are community-maintained sources, not certified FIFA feeds. Both preserved license files declare CC0. The original snapshot was downloaded on November 16, 2026; the manifest keeps the original download timestamp. Raw-file hashes are checked before every training run. See `data/download_manifest.json` and `data/sources.lock.json` for exact URLs and Git revisions.

Historical international scores can include extra time; they exclude shootout goals. Those scores are used only to construct historical features. Training labels use World Cup group-stage regulation results, where extra time is not played. The scope does not include knockout advancement.

### Experiment

| Evaluation | Training tournaments | Evaluation role |
|---|---|---|
| 2018 | 1986–2014 | Development replay |
| 2022 | 1986–2018 | Historical evaluation |
| 2026 | 1986–2022 | Final retrospective replay |

Each tournament's features are frozen before its opening match. No in-tournament results update the inputs. Priors and feature settings are fixed; this version performs no hyperparameter search. Feature scaling is fitted separately on each training partition. The class-frequency reference is a simple benchmark, not a second machine-learning model.

### What makes this model Bayesian?

1. Each coefficient has an explicit Normal prior.
2. Match outcomes have a categorical likelihood with structured softmax probabilities.
3. The code combines the likelihood and prior to obtain a posterior mode and curvature.
4. A **Laplace approximation** provides an approximate joint coefficient posterior.
5. Predictions average 4,096 posterior draws; the 5th and 95th percentiles give probability intervals.

The model is not MCMC, and ordinary regularized logistic regression alone would not produce the posterior predictive integration implemented here. Numerical convergence checks do not establish that the Gaussian approximation perfectly captures the true posterior.

### Project files

| Path | Purpose |
|---|---|
| `src/data.py` | Source checksums, cleaning, team-name alignment, fresh feature construction |
| `src/bayesian.py` | Bayesian likelihood, priors, analytic derivatives, Laplace posterior, safe NPZ serialization |
| `src/train.py` | Fixed chronological experiment, metrics, uncertainty summaries, plots, report |
| `src/predict.py` | Command-line probabilities and credible intervals for a pairing |
| `src/download.py` | Restore exact raw files from the preserved manifest |
| `tests/test_model.py` | Derivative checks, posterior behavior, team symmetry, serialization, temporal boundaries, labels |
| `data/processed/matches.csv` | Newly constructed feature table, suitable for a future MLP comparison |
| `models/bayesian_YEAR.npz` | Coefficient posterior draws and training-only feature scales |
| `models/context_YEAR.json` | Frozen team states and cutoff for that model |
| `reports/study_protocol.json` | Settings written before fitting this version |
| `reports/metrics.json` | Metrics, class results, prior/posterior predictive checks, optimizer diagnostics |
| `reports/predictions_YEAR.csv` | Probabilities and intervals without observed scores |
| `reports/scored_YEAR.csv` | Predictions joined to actual outcomes for evaluation |
| `reports/posterior_coefficients.csv` | Final model's coefficient posterior summary |

Probability intervals describe uncertainty about model probabilities, not a 90% guarantee that the predicted class will occur. Small samples, historical source corrections, approximate inference, and omitted team/player information limit conclusions. See the executed report for observed weaknesses rather than assuming a target accuracy.
