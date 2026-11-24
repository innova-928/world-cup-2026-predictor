# Bayesian Model 1: aligned experiment

Model 1 is a Bayesian multinomial logistic classifier with a Laplace posterior approximation.
It is not a hierarchical Poisson score model and does not use MCMC.

| Split | n | Accuracy | Log loss | Brier | RPS | Macro-F1 | Draw recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| validation | 4598 | 60.18% | 0.8713 | 0.5121 | 0.1705 | 0.4489 | 1.14% |
| test | 104 | 65.38% | 0.8486 | 0.4948 | 0.1581 | 0.4908 | 0.00% |
| test: group stage | 72 | 59.72% | 0.9023 | 0.5360 | 0.1648 | 0.4607 | 0.00% |
| test: knockout stage | 32 | 78.12% | 0.7279 | 0.4019 | 0.1429 | 0.5534 | 0.00% |

The test covers 72 group and 32 knockout matches. Scores include extra time but exclude penalty shootouts.
Features update before each match using previous results; model weights remain fixed after the pre-tournament refit.
These are retrospective rolling predictions, not forecasts made before the tournament.

Accuracy does not measure probability quality. RPS, log loss and Brier are lower-is-better scores.
Check the draw recall, calibration plot and the paired comparison before making claims of superiority.
Probability intervals describe parameter uncertainty under the approximate posterior, not all sources of uncertainty.

Training uses 27,753 matches; validation uses 4,598; final fitting uses 32,351 original observations.
The scaler matches the MLP augmented training scaler, but mirrored copies are not independent Bayesian observations.
No prior or model setting was selected by optimizing these test results. The test outcomes had already been viewed.
Source duplicate identities and same-day source ordering are retained for parity; see data_audit.json and METHOD.md.
