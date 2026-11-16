# Model 1: Logistic Regression — executed results

Target: 90-minute + stoppage-time outcome of a men's World Cup **group-stage** match.

All team features are frozen strictly before each tournament opens. No in-tournament results update features.

| Evaluation | Matches | Accuracy | Macro-F1 | Log loss | Prior log loss |
|---|---:|---:|---:|---:|---:|
| validation_2018 | 48 | 60.4% | 0.444 | 0.933 | 1.061 |
| test_2022 | 48 | 43.8% | 0.324 | 1.165 | 1.066 |
| test_2026 | 72 | 62.5% | 0.482 | 0.887 | 1.094 |

Selected C: **0.1**, selected only by 2018 validation log loss.

The 2022 log loss is worse than the class-frequency reference in this run. A good 2026 score alone is not evidence of stable performance.
Inspect draw recall: in the delivered run no match in either holdout has Draw as its highest-probability class. Draw probabilities are still exported.

## Protocol
- Initial training: 1986–2014 group-stage matches.
- Validation: 2018. C grid: 0.01, 0.1, 1, 10. No post-test tuning.
- 2022 historical test: refit on 1986–2018, evaluate on 2022.
- 2026 final replay: refit on 1986–2022; all history dates strictly earlier than 2026-06-11.
- 2026 predictions are exported without result columns. Scoring is a separate subsequent step.
- The frequency reference uses training labels only and is not a second fitted ML model.

## Limitations
- This is a retrospective replay made from the downloaded source revisions, not a prediction published before the tournament.
- Sources are community-maintained, not certified FIFA feeds. Dates filter out future matches, but historical corrections may have been made later.
- Only a few hundred World Cup group matches are available for supervised learning; holdout samples are small.
- Historical form/Elo inputs use recorded international scores, including extra time where present, excluding penalty shootouts. Supervised labels use only World Cup group matches, where extra time does not apply.
- Host feature indicates tournament co-host status, not stadium-specific travel advantage. Form does not adjust for opponent quality; Elo partly captures strength.
- Elo begins at 1500 in 1960, K=20 for friendlies and 40 otherwise, home adjustment=100. These constants are fixed a priori, not tuned on holdouts.
- No injuries, lineups, betting odds, player features, or advanced probability calibration.
- Draws may rarely be the highest-probability class; inspect per-class recall and the confusion matrix.
- No claim of betting profitability, causal feature effects, or generalization to knockout matches.

See metrics.json for per-class results and data_audit.json for date boundaries.
