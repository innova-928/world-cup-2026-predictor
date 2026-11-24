import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize._numdiff import approx_derivative
from src.bayesian import BayesianOutcomeModel, objective
from src.data import ROOT, FEATURES, build, align_world_cup, partner
from src.train import evaluate


def synthetic(n=180):
    rng = np.random.default_rng(97)
    frame = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    neutral = np.arange(n) % 3 != 0
    frame['is_home'] = (~neutral).astype(float)
    y = rng.integers(0, 3, n)
    return frame, y, neutral


class BayesianTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y, cls.neutral = synthetic()
        cls.model = BayesianOutcomeModel(draws=256).fit(cls.x, cls.y, cls.neutral)

    def test_likelihood_derivatives(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(25, 5))
        y = rng.integers(0, 3, 25)
        theta = rng.normal(size=10)
        precision = rng.uniform(.5, 2, 10)
        gradient = approx_derivative(lambda t: objective(t, x, y, precision)[0], theta).ravel()
        hessian = approx_derivative(lambda t: objective(t, x, y, precision)[1], theta)
        np.testing.assert_allclose(objective(theta, x, y, precision)[1], gradient, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(objective(theta, x, y, precision, True), hessian, rtol=1e-6, atol=1e-7)

    def test_scaler_parity_and_likelihood_count(self):
        aug, _ = partner.augment(self.x, self.y, self.neutral)
        std = partner.Standardizer().fit(aug)
        np.testing.assert_array_equal(self.model.mean, std.mu)
        np.testing.assert_array_equal(self.model.scale, std.sd)
        self.assertEqual(self.model.diagnostics['likelihood_observations'], len(self.y))
        self.assertEqual(self.model.diagnostics['scaler_rows_including_mirrors'], len(aug))

    def test_neutral_symmetry_per_posterior_draw(self):
        x = self.x.iloc[:12]
        mirrored, _ = partner.mirror(x)
        p = self.model.samples(x, np.ones(len(x), bool))
        pm = self.model.samples(mirrored, np.ones(len(x), bool))
        np.testing.assert_allclose(p, pm[:, :, ::-1], atol=1e-14)
        np.testing.assert_allclose(p.sum(axis=2), 1, atol=1e-14)

    def test_non_neutral_uses_original_orientation(self):
        x = self.x.iloc[:12]
        p = self.model.samples(x, np.zeros(len(x), bool))
        raw = self.model._probabilities(self.model.standardized(x), self.model.posterior)
        np.testing.assert_array_equal(p, raw)

    def test_save_load_and_batched_prediction(self):
        x, n = self.x.iloc[:13], self.neutral[:13]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.npz'
            self.model.save(path)
            restored = BayesianOutcomeModel.load(path)
            for a, b in zip(self.model.predict(x, n, 4), restored.predict(x, n, 13)):
                np.testing.assert_allclose(a, b, atol=1e-14)
        mean, lo, hi = self.model.predict(x, n)
        self.assertTrue(np.all(hi >= lo))
        self.assertTrue(np.all((mean >= 0) & (mean <= 1)))
        self.assertGreater(float(np.max(hi-lo)), .01)

    def test_pre_match_feature_timing(self):
        frame = pd.DataFrame({'date': pd.to_datetime(['2020-01-01', '2020-01-10', '2020-01-20']),
                              'home_team': ['A']*3, 'away_team': ['B']*3,
                              'home_score': [1, 0, 2], 'away_score': [0, 1, 2],
                              'tournament': ['Friendly']*3, 'neutral': [True]*3})
        original, _, _ = partner.build_features(frame)
        changed = frame.copy()
        changed.loc[1, 'home_score'] = 8
        modified, _, _ = partner.build_features(changed)
        np.testing.assert_array_equal(original.iloc[:2], modified.iloc[:2])
        self.assertFalse(np.array_equal(original.iloc[2], modified.iloc[2]))

    def test_metrics_match_partner(self):
        p = np.array([[.6, .3, .1], [.3, .5, .2], [.2, .3, .5]])
        y = np.array([0, 1, 2])
        ours = evaluate(p, y)
        self.assertEqual(ours['accuracy'], 1)
        self.assertEqual(ours['draw_recall'], 1)
        for key, value in partner.score(p, y).items():
            self.assertEqual(ours[key], value)
        expected_rps = np.mean([(.4**2+.1**2)/2, (.3**2+.2**2)/2, (.2**2+.5**2)/2])
        self.assertAlmostEqual(ours['rps'], expected_rps)

    def test_target_uses_extra_time_before_penalties(self):
        import json
        fixture = {'matches': [{'date': '2026-07-01', 'team1': 'A', 'team2': 'B',
                                'score': {'ft': [1, 1], 'et': [2, 1], 'p': [3, 5]}}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fixture.json'
            path.write_text(json.dumps(fixture), encoding='utf-8')
            row = partner.load_openfootball(str(path)).iloc[0]
            self.assertEqual((row.score1, row.score2), (2, 1))

    @unittest.skipUnless((ROOT / 'data/raw/results.csv').exists(), 'Run src.download for pinned data integration check')
    def test_pinned_data_alignment(self):
        df, x, y, neutral, masks, stages, audit = build()
        self.assertEqual(audit['split_counts'], {'train': 27753, 'validation': 4598, 'test': 104})
        self.assertEqual(list(x.columns), FEATURES)
        self.assertEqual(len(FEATURES), 21)
        self.assertEqual((stages == 'group').sum(), 72)
        test = df[masks['test']].copy()
        fixtures = partner.load_openfootball(str(ROOT / 'data/raw/worldcup_2026.json'))
        test.iloc[0, test.columns.get_loc('home_score')] += 1
        with self.assertRaisesRegex(ValueError, 'Score mismatch'):
            align_world_cup(test, fixtures)


if __name__ == '__main__':
    unittest.main()
