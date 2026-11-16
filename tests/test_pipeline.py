import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import FEATURES, LABELS, match_features, team_state, load_worldcup, load_history
from src.model import fit_model, probabilities


def synthetic_history():
    rows = []
    for day in range(1, 9):
        rows.append({'date': pd.Timestamp(f'2020-01-{day:02}'), 'home_team': 'A', 'away_team': 'B',
                     'home_score': day % 3, 'away_score': 1, 'tournament': 'Friendly', 'neutral': True})
    return pd.DataFrame(rows)


class LeakageAndProbabilityTests(unittest.TestCase):
    def test_cutoff_excludes_current_and_future_results(self):
        history = synthetic_history()
        original, audit = team_state(history, '2020-01-07')
        altered = history.copy()
        altered.loc[altered.date >= '2020-01-07', ['home_score', 'away_score']] = [50, 0]
        updated, _ = team_state(altered, '2020-01-07')
        self.assertEqual(original, updated)
        self.assertEqual(audit['history_max_date'], '2020-01-06')
        self.assertEqual(audit['history_rows'], 6)

    def test_recent_form_uses_home_and_away_matches(self):
        state, _ = team_state(synthetic_history(), '2020-01-09')
        self.assertEqual(state['B']['history_matches'], 8)
        self.assertEqual(state['B']['recent_matches'], 5)
        expected = np.mean([3 if 1 > d % 3 else 1 if 1 == d % 3 else 0 for d in range(4,9)])
        self.assertAlmostEqual(state['B']['form'], expected)

    def test_team_swap_and_invalid_teams(self):
        state, _ = team_state(synthetic_history(), '2020-01-09')
        forward = match_features(state, 'A', 'B', ['A'])
        reverse = match_features(state, 'B', 'A', ['A'])
        for feature in FEATURES:
            self.assertAlmostEqual(forward[feature], -reverse[feature])
        with self.assertRaises(ValueError):
            match_features(state, 'A', 'Unknown', [])
        with self.assertRaises(ValueError):
            match_features(state, 'A', 'A', [])

    def test_probabilities_normalized_and_symmetric(self):
        rng = np.random.default_rng(42)
        frame = pd.DataFrame(rng.normal(size=(60, len(FEATURES))), columns=FEATURES)
        frame['target'] = LABELS * 20
        model = fit_model(frame, 0.1)
        p = probabilities(model, frame)
        reverse = probabilities(model, -frame[FEATURES])
        np.testing.assert_allclose(p.sum(axis=1), 1)
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue((p >= 0).all())
        np.testing.assert_allclose(p, reverse[:, [1,0,2]], atol=1e-12)

    def test_conflicting_scores_are_both_excluded(self):
        history = synthetic_history()
        bad = history.iloc[[0]].copy()
        bad['home_score'] = 99
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'history.csv'
            pd.concat([history,bad]).to_csv(path,index=False)
            clean = load_history(path)
        self.assertEqual(len(clean), 7)
        self.assertEqual(clean.attrs['ambiguous_history_rows_excluded'], 2)

    def test_only_group_stage_and_regulation_scores(self):
        groups = [{'date':'2022-11-20', 'team1':f'A{i}', 'team2':f'B{i}',
                   'group':'Group A', 'score':{'ft':[1,1], 'et':[2,1]}} for i in range(48)]
        knockout = {'date':'2022-12-18', 'team1':'X', 'team2':'Y', 'score':{'ft':[2,2], 'et':[3,3]}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'wc.json'
            path.write_text(json.dumps({'matches':groups+[knockout]}))
            loaded = load_worldcup(path,2022)
        self.assertEqual(len(loaded),48)
        self.assertEqual(set(loaded.target), {'Draw'})


if __name__ == '__main__':
    unittest.main()
