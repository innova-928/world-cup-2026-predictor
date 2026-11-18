# Model 1: mathematical and experimental specification

## Research question

Can a Bayesian model use pre-tournament team information to estimate World Cup group-stage outcomes, while expressing uncertainty about its predicted probabilities?

This model independently produces the final outcome probabilities. A future MLP would independently solve the same task; Model 1 is not an upstream feature generator for Model 2.

## Inputs and preparation

The five signed predictors are Team A minus Team B:

| Feature | Definition |
|---|---|
| Elo difference | Ratings initialized at 1500 using international matches from 1960; K=24; 60-point nominal home adjustment at non-neutral venues |
| Recent points difference | Mean points over the last ten recorded matches: win=3, draw=1, loss=0; at least five matches required |
| Recent goal-balance difference | Mean goals scored minus conceded over the same recent window |
| Rest-days difference | Days since the last recorded match at the tournament cutoff, capped at 60 |
| Host difference | Whether A is a tournament host minus whether B is a host; all 2026 co-hosts qualify |

The settings are modeling assumptions fixed before running this rebuild, not optimized using evaluation results. Elo is a deterministic input rating, not a second Bayesian or time-series model. Same-day Elo updates are batched. Recent statistics include both home and away appearances; identical-date ties are processed in deterministic source-key order.

Each tournament uses only matches strictly before its first game. Team states remain fixed throughout that tournament. A player's injury or a result from an earlier group-stage game therefore cannot enter the features.

For each training fold, divide each feature by its training root-mean-square value. A zero RMS is replaced by one. Do not center: preserving the sign change under team swapping is part of the model. Scaling is never refitted on evaluation rows.

Normalize historical successor names to align sources (for example West Germany to Germany, Soviet Union to Russia, and Yugoslavia to Serbia). This is a source-alignment assumption, not a political equivalence claim. Exact duplicate match records are collapsed; all members of a contradictory match-identity group are excluded. Exclusion counts and cutoffs are recorded in the audit.

## Likelihood

Let x be the five-dimensional scaled difference vector, beta the five win coefficients, a the draw intercept, and g the draw coefficient for the absolute scaled Elo gap. Define:

```text
s = beta · x
d = a + g * abs(x_elo)

[p(A wins), p(draw), p(B wins)] = softmax([s, d, -s])
y_i ~ Categorical(p_i)
```

There are **seven parameters**. With A and B exchanged, x becomes -x: the two win probabilities exchange, while the draw probability stays the same. This property holds for each posterior draw, not only on average. Each training match contributes exactly one likelihood observation; there is no mirrored pseudo-replication.

Positive beta_j increases the A-versus-B log odds as x_j increases; the log-odds contrast is `2 * beta · x`. The draw slope describes how the draw logit changes with absolute Elo gap. The full draw probability also depends on both win logits. Coefficients represent conditional associations, not causal effects.

## Priors and inference

Independent priors (second Normal argument is standard deviation):

```text
beta_j ~ Normal(0, 1), j = 1,...,5
a      ~ Normal(0, 1.5)
g      ~ Normal(0, 1)
```

Bayes' rule gives `p(theta | X, y) proportional to p(y | X, theta) p(theta)`. The implementation minimizes negative log likelihood plus the negative log prior. It computes an analytic gradient and Hessian; tests compare both against finite differences.

At the posterior mode theta_hat, let H be the Hessian of the negative log posterior. The Laplace approximation is:

```text
p(theta | X, y) approximately Normal(theta_hat, inverse(H))
```

The mode must have maximum absolute gradient at most 1e-5 and a positive-definite Hessian. The code records the optimizer status, gradient, Hessian minimum eigenvalue, and condition number. It draws 4,096 coefficient vectors from the approximate Gaussian with seed 4420.

Prediction is the mean of `p(y_new | x_new, theta)` across draws. The 5th and 95th percentiles yield a 90% equal-tail credible interval for each conditional probability. The mean is not required to be the midpoint of the interval, and interval endpoints across classes are not required to sum to one. Every sampled probability vector does sum to one.

This is approximate Bayesian inference, not MCMC. R-hat and MCMC effective sample size do not apply. The intervals are conditional on fixed priors, feature construction, and the Laplace approximation. They omit uncertainty in Elo estimation, data corrections, and model specification.

## Evaluation and checks

- Fit on 1986–2014; evaluate 2018 as a development replay.
- Refit on 1986–2018; evaluate 2022.
- Refit on 1986–2022; evaluate 2026.
- Use no hyperparameter search in this version. Reusing outcomes previously seen in an earlier project means the study remains exploratory, even though the new pipeline enforces chronological splits.
- Primary metric: Log Loss. Secondary metrics: Accuracy, Macro-F1, draw recall, and multiclass Brier Score (sum over classes, then mean over matches; range 0–2).
- Reference: training draw frequency, with the remaining mass split evenly between A/B wins.
- Prior predictive check: measure how often priors imply probability above 0.95 on training inputs, and summarize their average class probabilities.
- Posterior predictive check: for each coefficient draw, sample one outcome per evaluation match and compare replicated class counts with observed counts. These diagnostics do not tune or refit the model.
- Calibration figures use four approximately equal-size bins and are descriptive only because evaluation samples are small.

Comparing future models requires identical outcome definitions, information cutoffs, and evaluation matches. Extra MLP tuning must use development data and be reported transparently; the already viewed 2022/2026 replays cannot be described as fresh untouched tests.

## Sources

- [Stan reference manual: Laplace approximation](https://mc-stan.org/docs/reference-manual/laplace.html). The mathematical approach is used here; Stan is not a project dependency.
- [SciPy optimize.minimize](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html). The implementation uses the trust-exact optimizer with analytic derivatives.
- [International Football Results](https://github.com/martj42/international_results).
- [OpenFootball World Cup](https://github.com/openfootball/worldcup.json).
