"""Predict a hypothetical 2026 group-stage pairing using frozen pre-tournament state."""
import argparse
import json
import joblib
import pandas as pd
from .features import ROOT, match_features, canonical
from .model import probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--team-a', required=True)
    parser.add_argument('--team-b', required=True)
    parser.add_argument('--model', default=str(ROOT/'models'/'logistic_regression.joblib'))
    args = parser.parse_args()
    # Load only artifacts you trust: joblib uses Python pickle internally.
    artifact = joblib.load(args.model)
    features = match_features(artifact['states'], args.team_a, args.team_b, artifact['hosts'])
    p = probabilities(artifact['pipeline'], pd.DataFrame([features]))[0]
    print(json.dumps({'team_a': canonical(args.team_a), 'team_b': canonical(args.team_b),
                      'information_cutoff_exclusive': artifact['cutoff'], 'scope': 'hypothetical 2026 World Cup group-stage match',
                      'probabilities': dict(zip(artifact['labels'], map(float, p))),
                      'prediction': artifact['labels'][p.argmax()]}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
