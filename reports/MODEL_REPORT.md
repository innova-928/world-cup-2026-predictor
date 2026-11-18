# Model 1: Bayesian Modeling — executed results

This independent rebuild uses Bayesian multinomial logistic regression. Model 2 is not implemented.

**Scope:** men's World Cup group-stage results after 90 minutes plus stoppage time.
**Study status:** retrospective exploratory analysis. Earlier project results for 2022 and 2026 were already viewed; these are not newly untouched tests or pre-event forecasts.

| Replay | Training matches | Evaluation matches | Accuracy | Macro-F1 | Draw recall | Log loss | Reference log loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2018 | 348 | 48 | 60.4% | 0.443 | 0.0% | 0.936 | 1.061 |
| 2022 | 396 | 48 | 41.7% | 0.303 | 0.0% | 1.114 | 1.066 |
| 2026 | 444 | 72 | 58.3% | 0.452 | 0.0% | 0.887 | 1.094 |

## What the results show

- 2018: model log loss is lower (better) than the training-frequency reference; draw recall is 0.0%.
- 2022: model log loss is higher (worse) than the training-frequency reference; draw recall is 0.0%.
- 2026: model log loss is lower (better) than the training-frequency reference; draw recall is 0.0%.

The reference estimates the training draw rate and divides remaining mass equally between A and B. It is a non-ML benchmark, not a second course model.

## What is Bayesian here?
- Normal priors are specified for all seven coefficients. A categorical likelihood uses one observation per match.
- The posterior mode and analytic Hessian define a Gaussian Laplace approximation. Predictions average 4,096 draws from that approximate posterior.
- This is not MCMC. There are no MCMC chains, R-hat values, or effective sample sizes to report. Mode gradients and Hessian diagnostics are saved instead.
- A 90% probability interval describes parameter uncertainty conditional on this model, prior, and data; it is not a guarantee about the match outcome.

## Design and interpretation
- Team A/B swapping exactly exchanges win probabilities and preserves draw probability for every posterior draw.
- Five signed features enter the win logit. The draw logit has an intercept and an absolute Elo-gap term.
- Features are scaled using training-only root-mean-square values, without centering. No duplicated or mirrored matches inflate the Bayesian likelihood.
- Priors, feature settings, and posterior sample count were fixed before this version ran. 2018 is a development replay; no hyperparameter search was performed.
- Each fit uses only earlier tournaments. Features stay frozen before the opening date of each tournament.

## Limitations
- Only a few hundred labeled World Cup matches are available; evaluation samples are small and matches are not fully independent.
- The Gaussian posterior approximation may miss skew or tail behavior. The optimizer diagnostics do not prove approximation accuracy; MCMC cross-checking would be future work.
- Intervals omit uncertainty in the constructed Elo/form features, source errors, and model specification.
- Historical international scores can include extra time but exclude shootouts. They are only historical inputs; supervised labels come from group-stage regulation scores.
- The preserved community datasets are not certified FIFA feeds. Post-event corrections may exist in the snapshot.
- Historical successor-team names are aligned by a documented convention; this is an approximation.
- No player lineups, injuries, betting odds, or knockout-advancement predictions are included.
- A/B nominal labels and tournament-host status do not describe exact stadium home advantage.

## Outputs
- `metrics.json`: complete class metrics, posterior predictive checks, and numerical diagnostics.
- `predictions_YEAR.csv`: probabilities and 90% intervals, without observed scores.
- `scored_YEAR.csv`: predictions with observed outcomes for retrospective analysis.
- `posterior_coefficients.csv` and `posterior_coefficients.png`: coefficient uncertainty.
- `data_audit.json`: raw-file hashes, cleaning counts, and temporal boundaries.

## Method references
- [Stan reference: Laplace approximation](https://mc-stan.org/docs/reference-manual/laplace.html). The implementation here uses NumPy/SciPy, not Stan.
- [SciPy minimize](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html).
