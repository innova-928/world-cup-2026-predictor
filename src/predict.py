"""Predict a dated hypothetical matchup from the preserved data snapshot."""
import argparse
import json
from .bayesian import BayesianOutcomeModel
from .data import ROOT, LABELS, hypothetical_features, verify_sources


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--team-a', required=True)
    ap.add_argument('--team-b', required=True)
    ap.add_argument('--date', required=True, help='YYYY-MM-DD, no earlier than 2026-06-11')
    ap.add_argument('--home', action='store_true', help='Team A has home advantage; default is neutral')
    args = ap.parse_args()
    verify_sources()
    x, metadata = hypothetical_features(args.team_a, args.team_b, args.date, neutral=not args.home)
    model = BayesianOutcomeModel.load(ROOT / 'models/bayesian_test.npz')
    p, lo, hi = model.predict(x, [not args.home])
    metadata['probabilities'] = {label: {'mean': float(p[0, k]), 'q05': float(lo[0, k]), 'q95': float(hi[0, k])}
                                 for k, label in enumerate(LABELS)}
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
