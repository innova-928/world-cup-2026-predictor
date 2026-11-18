import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from src.bayesian import BayesianOutcomeModel, design, objective
from src.data import FEATURES, LABELS, snapshot, matchup, read_history, read_world_cup
from src.train import evaluate


def synthetic_training(n=250):
    rng = np.random.default_rng(12)
    x = rng.normal(size=(n, 5))
    logits = np.column_stack([1.5 * x[:, 0], np.full(n, -.4), -1.5 * x[:, 0]])
    probabilities = softmax(logits, axis=1)
    y = (rng.random(n)[:, None] > probabilities.cumsum(axis=1)).sum(axis=1)
    frame = pd.DataFrame(x, columns=FEATURES)
    frame['target'] = np.array(LABELS)[y]
    return frame


class BayesianTests(unittest.TestCase):
    def test_analytic_derivatives_against_finite_differences(self):
        rng = np.random.default_rng(4)
        z = design(rng.normal(size=(15, 5)))
        theta, y, precision = rng.normal(size=7), np.arange(15) % 3, np.ones(7)
        _, gradient, hessian = objective(theta, z, y, precision)
        step = 1e-5
        numeric_gradient, numeric_hessian = np.zeros(7), np.zeros((7, 7))
        for i in range(7):
            offset = np.eye(7)[i] * step
            plus = objective(theta + offset, z, y, precision)
            minus = objective(theta - offset, z, y, precision)
            numeric_gradient[i] = (plus[0] - minus[0]) / (2 * step)
            numeric_hessian[:, i] = (plus[1] - minus[1]) / (2 * step)
        np.testing.assert_allclose(gradient, numeric_gradient, atol=1e-7)
        np.testing.assert_allclose(hessian, numeric_hessian, atol=1e-7)

    def test_posterior_learning_uncertainty_symmetry_and_serialization(self):
        frame = synthetic_training()
        model = BayesianOutcomeModel(draws=1024).fit(frame)
        self.assertGreater(model.mode[0], .5)
        self.assertGreater(np.linalg.eigvalsh(model.covariance).min(), 0)
        mean, lower, upper = model.predict(frame)
        reverse = model.predict(-frame[FEATURES])
        for forward, swapped in zip((mean, lower, upper), reverse):
            np.testing.assert_allclose(forward, swapped[:, [2, 1, 0]], atol=1e-12)
        np.testing.assert_allclose(mean.sum(axis=1), 1)
        self.assertTrue(np.isfinite(mean).all())
        self.assertTrue((mean >= 0).all())
        self.assertTrue((upper > lower).all())
        self.assertTrue(((lower >= 0) & (upper <= 1)).all())
        self.assertLess(evaluate(frame.target, mean)['log_loss'], np.log(3))
        original_scale = model.scale.copy()
        model.predict(frame.assign(**{FEATURES[0]: frame[FEATURES[0]] * 1000}))
        np.testing.assert_array_equal(model.scale, original_scale)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'model.npz'
            model.save(path)
            loaded = BayesianOutcomeModel.load(path)
            np.testing.assert_array_equal(mean, loaded.predict(frame)[0])

    def test_label_order_is_not_assumed_alphabetical(self):
        probabilities = np.array([[.8, .1, .1], [.1, .8, .1], [.1, .1, .8]])
        scores = evaluate(LABELS, probabilities)
        self.assertAlmostEqual(scores['accuracy'], 1)
        self.assertAlmostEqual(scores['log_loss'], -np.log(.8))
        self.assertAlmostEqual(scores['draw_recall'], 1)


class DataTests(unittest.TestCase):
    def history(self):
        return pd.DataFrame([{'date': pd.Timestamp(f'2020-01-{day:02}'), 'home_team': 'A', 'away_team': 'B',
                              'home_score': day % 3, 'away_score': 1, 'neutral': True, 'tournament': 'Friendly'}
                             for day in range(1, 12)])

    def test_cutoff_excludes_opening_day_and_future(self):
        history = self.history()
        before, audit = snapshot(history, '2020-01-09')
        history.loc[history.date >= '2020-01-09', ['home_score', 'away_score']] = [100, 0]
        after, _ = snapshot(history, '2020-01-09')
        self.assertEqual(before, after)
        self.assertEqual(audit['latest_history_date'], '2020-01-08')
        forward, reverse = matchup(before, 'A', 'B', ['A']), matchup(before, 'B', 'A', ['A'])
        for feature in FEATURES:
            self.assertEqual(forward[feature], -reverse[feature])
        with self.assertRaises(ValueError):
            matchup(before, 'A', 'A', [])
        with self.assertRaises(ValueError):
            matchup(before, 'A', 'Unknown', [])

    def test_conflicting_results_are_excluded_and_recent_window_is_ten(self):
        history = self.history()
        state, _ = snapshot(history, '2020-01-12')
        self.assertEqual(state['A']['recent_matches'], 10)
        self.assertEqual(state['B']['recent_matches'], 10)
        duplicate = history.iloc[[0]].assign(home_score=99)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'history.csv'
            pd.concat([history, duplicate]).to_csv(path, index=False)
            cleaned, audit = read_history(path)
        self.assertEqual(len(cleaned), 10)
        self.assertEqual(audit['ambiguous_rows_excluded'], 2)

    def test_world_cup_uses_group_stage_and_regulation_scores(self):
        fixtures = [{'date': '2022-11-20', 'team1': f'A{i}', 'team2': f'B{i}', 'group': 'Group A',
                     'score': {'ft': [1, 1], 'et': [2, 1]}} for i in range(48)]
        fixtures.append({'date': '2022-12-18', 'team1': 'X', 'team2': 'Y', 'score': {'ft': [1, 0]}})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'worldcup.json'
            path.write_text(json.dumps({'matches': fixtures}), encoding='utf-8')
            frame = read_world_cup(path, 2022)
        self.assertEqual(len(frame), 48)
        self.assertEqual(set(frame.target), {'Draw'})


if __name__ == '__main__':
    unittest.main()
