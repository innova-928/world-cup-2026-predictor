# Partner reference implementation

`wc_mlp.py` is an unmodified copy of the file supplied in `C:/Users/25567/Desktop/Files/New folder` on 2026-11-23. The original identifies Hannah Wimpy and Bowen Zhang as authors.

SHA256: `2aadeaa4b26502d9d74014b5b1cf092d09d91bc23c62be002bc5237d83308af6`.

The Bayesian adapter imports its feature pipeline and metric definitions so both methods use the same inputs. The reference source retains its original behavior, including unsymmetrized validation selection, a warning-only score cross-check, a hierarchical-model placeholder and a seed-SD-based tie suggestion. Those report statements are not adopted by the combined analysis. See METHOD.md for limitations and use reports/table1.csv and reports/COMPARISON.md instead of the raw reference table.

`python -m src.compare` reruns the full MLP with five seeds and pinned local inputs in a temporary directory. It retains metrics.csv, predictions_wc2026.csv, run_summary.json and four diagnostic PNG plots under reports/partner_mlp, excluded from Git but included in the complete ZIP. The obsolete table1.csv and fill_in.txt templates and unused end-of-snapshot elo_top15.csv are discarded. The partner's original desktop files are not modified.
