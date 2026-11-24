# Aligned comparison

Same pinned sources, 21 features, chronological splits and 104 rolling pre-match test predictions.

| Model | Test accuracy | Log loss | Brier | RPS |
|---|---:|---:|---:|---:|
| Base rate | 47.12% | 1.0668 | 0.6452 | 0.2338 |
| Elo-only logistic | 64.42% | 0.8513 | 0.4999 | 0.1606 |
| MLP [32, 16] (mean over 5 seeds) | 64.62% | 0.8505 | 0.4966 | 0.1586 |
| MLP ensemble (5 seeds) | 64.42% | 0.8493 | 0.4959 | 0.1583 |
| Bayesian multinomial logistic regression | 65.38% | 0.8486 | 0.4948 | 0.1581 |

Bayesian minus MLP ensemble RPS: -0.000181; descriptive paired IID bootstrap 95% interval [-0.006099, +0.005397].
Shared teams and tournament dependence limit this interval. A small point difference is not evidence of reliable superiority or equivalence.
Both methods fail to select any draws by argmax in this test set; compare probabilities as well as accuracy.

Model 1 is Bayesian multinomial logistic regression with a Laplace approximation, not a hierarchical Poisson model.
The partner source is unchanged. Its generated table1.csv still has an obsolete hierarchical-model placeholder; use reports/table1.csv instead.
The MLP selects epochs and architecture with unsymmetrized validation probabilities but evaluates symmetrized probabilities. This behavior is retained for reproduction.
The Bayesian scaler uses the same augmented training rows; its likelihood counts each original observation once.
No settings were tuned to beat these test scores; the analysis is retrospective and exploratory.
