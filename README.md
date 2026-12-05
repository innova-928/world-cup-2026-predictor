# Predicting 2026 FIFA World Cup Match Outcomes

Bayesian classification and a NumPy MLP for retrospective prediction of match outcomes: win, draw, or loss.

Requires Python 3.12. Run from the project directory:

```bash
python -m pip install -r requirements.txt
python -m src.download
python -m src.train
python -m src.compare
```

Results are saved in `reports/` and trained Bayesian models in `models/`.
