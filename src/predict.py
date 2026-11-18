"""Predict a hypothetical pairing using frozen pre-tournament information."""
import argparse
import json

import pandas as pd

from .bayesian import BayesianOutcomeModel
from .data import ROOT, LABELS, matchup, team_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--team-a', required=True)
    parser.add_argument('--team-b', required=True)
    parser.add_argument('--year', choices=[2018, 2022, 2026], type=int, default=2026)
    args = parser.parse_args()
    model = BayesianOutcomeModel.load(ROOT / f'models/bayesian_{args.year}.npz')
    context = json.loads((ROOT / f'models/context_{args.year}.json').read_text(encoding='utf-8'))
    frame = pd.DataFrame([matchup(context['states'], args.team_a, args.team_b, context['hosts'])])
    mean, low, high = model.predict(frame)
    output = {'model': 'Bayesian multinomial logistic regression (Laplace posterior)',
              'team_a': team_name(args.team_a), 'team_b': team_name(args.team_b),
              'cutoff_exclusive': context['cutoff'], 'scope': 'Hypothetical group-stage pairing; not a live forecast',
              'prediction': LABELS[int(mean[0].argmax())],
              'probabilities': {label: {'mean': float(mean[0, i]), 'lower_90': float(low[0, i]),
                                         'upper_90': float(high[0, i])} for i, label in enumerate(LABELS)}}
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
