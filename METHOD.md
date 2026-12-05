# Model 1: method and alignment

## What is shared

The adapter imports the partner's unmodified `load_results`, `build_features`, `mirror`, `augment`, `Standardizer`, `score` and `ece`. Labels, feature order, initial Elo, venue bonus, goal-margin multiplier, tournament-specific K factors, last-ten-match form windows and stable chronological ordering therefore match the MLP. Dates and row counts are documented in README.md and reports/study_protocol.json.

`home_exp` and `away_exp` are the fractions of ten available recent matches, not career experience. `is_home` is one for a non-neutral venue. Elo updates use a 100-point home bonus, with K=60 for World Cup, 50 for continental tournaments, 40 for qualifiers/nations leagues, 30 for other matches and 20 for friendlies. History warms up from 1872 with initial Elo 1500. The exact implementation is the source of truth.

The same original observations are used for training and evaluation. The same scaler is fitted on original training rows plus neutral mirrored copies. The MLP trains on the augmented rows; Bayesian Model 1 does not treat deterministic mirrored copies as new independent evidence. This distinction preserves posterior uncertainty rather than doubling the information from neutral matches.

## Likelihood and priors

Let x contain the 21 standardized features and an intercept, and W be a 22-by-2 coefficient matrix. For the original match orientation:

```
logits = [x @ W[:, 0], 0, x @ W[:, 1]]
p = softmax(logits)
y ~ Categorical(p)
```

Draw is the reference class. There are 44 parameters. Each standardized slope has an independent Normal(0,1) prior; the two intercepts have independent Normal(0,1.5) priors. Values denote standard deviations. The priors are fixed rather than selected using validation or test scores. A proper Gaussian prior makes the Hessian positive definite despite one-hot/intercept redundancy.

The MAP minimizes the sum of categorical negative log likelihoods plus Gaussian negative log prior. Analytic derivatives are used by SciPy's trust-exact optimizer. The posterior approximation is Normal(MAP, inverse Hessian of negative log posterior). We draw 4,096 coefficient samples with seed 4420 and average their probabilities. Saved diagnostics include gradient convergence and the smallest Hessian eigenvalue.

This is a Bayesian categorical regression with a **Laplace approximation**, not MCMC, a hierarchical team-strength model or a Poisson goals model. Approximation quality and prior choice remain limitations. Posterior intervals only reflect uncertainty represented by this model.

## Neutral-venue prediction

For each posterior draw, neutral-match probabilities are averaged with the swapped-team probabilities reversed into the original label order. The same averaging policy is used by the partner MLP at inference. This guarantees Team 1 / Team 2 symmetry for neutral predictions. It is a prediction-time symmetrization; the categorical likelihood above uses original observations. Non-neutral matches retain their original home-team orientation.

The reported probability is the posterior sample mean; q05 and q95 are equal-tail 90% intervals for the symmetrized conditional probability. These are not prediction intervals for scorelines or a guarantee that outcomes will fall inside an interval. Their endpoints need not sum to one across classes.

## Validation, final fit and testing

The validation model fits training matches only. The final model refits training plus validation matches, then predicts all 104 test matches with fixed weights and scaler. Model 1 has no hyperparameter grid. The partner MLP uses six architecture/regularization combinations, early stopping on validation, five seeds and final refits using the selected epochs.

Both pipelines are **rolling pre-match**: a match's own result cannot enter its features, but completed earlier test matches update Elo and form for later test fixtures. Thus this experiment is not a forecast of the entire tournament made on June 10. It also does not forecast knockout participants before they qualify; it conditions on the actual matchup.

The target is the recorded result after extra time, if any, and before penalties. OpenFootball's extra-time score is used when available; otherwise its full-time score is used. A match decided on penalties remains a draw in the three-class target. It does not predict which team advances.

## Metrics and interpretation

Accuracy uses the largest probability. Macro-F1 gives equal weight to each class; draw recall exposes models that never select draws. Log loss is mean negative log probability of the observed class. Multiclass Brier is the mean sum of three squared probability errors. RPS is the mean of squared cumulative probability errors at the first two ordered class boundaries, divided by two. Top-label ECE uses the partner's ten-bin definition and is only a descriptive calibration measure.

The comparison runs the original MLP on the exact pinned raw inputs, verifies identical row identities, scores, stage and actual labels, and joins its reported metrics with Model 1. A paired 20,000-replicate bootstrap estimates a descriptive interval for Bayesian-minus-MLP mean test RPS. Its IID match assumption ignores repeated-team/tournament dependence; it cannot establish equivalence. Training-seed variability also is not the uncertainty of a paired test-set performance difference.

## Known limitations retained or addressed

- Source duplicate match identities and repeated team/date records are retained to match the partner. The audit records their counts. Stable source order is not a substitute for kickoff times when a team has multiple records on one date.
- The partner validates/early-stops using raw, unsymmetrized probabilities, while final evaluation symmetrizes neutral predictions. Its source is kept unchanged to reproduce the current experiment; a future jointly revised protocol should align selection with inference.
- Our cross-check fails on missing, ambiguous, reused or score-mismatched fixtures; the original partner script only warns. The pinned snapshot passes all 104 checks.
- The test is small and was already examined before this alignment. Results are retrospective/exploratory, not a pristine prospective holdout. No test-driven threshold or architecture tuning was added.
- Both classifiers have zero test draw recall with argmax. This does not mean their assigned draw probabilities are zero; it does limit claims about three-class classification.
- Do not infer strong calibration from a single ECE. Small samples, bin choice, model misspecification and distribution shift matter.
- The comparison runner excludes obsolete partner report templates, including a hierarchical-model placeholder and a seed-SD-based tie suggestion. Use the combined reports/table1.csv and COMPARISON.md for the project.
