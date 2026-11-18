"""Categorical Bayesian regression with a Gaussian Laplace posterior approximation.

The A/B symmetry is part of the likelihood; each match is observed exactly once.
This is not MCMC and is not a renamed frequentist LogisticRegression estimator.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from .data import FEATURES, LABELS

PARAMETERS = [f'win_{feature}' for feature in FEATURES] + ['draw_intercept', 'draw_absolute_elo_gap']


def design(x):
    """Rows index matches, classes (A win/draw/B win), and seven parameters."""
    x = np.asarray(x, dtype=float)
    z = np.zeros((len(x), 3, 7))
    z[:, 0, :5] = x
    z[:, 2, :5] = -x
    z[:, 1, 5] = 1
    z[:, 1, 6] = np.abs(x[:, 0])
    return z


def objective(theta, z, y, precision):
    logits = z @ theta
    p = softmax(logits, axis=1)
    loss = np.sum(logsumexp(logits, axis=1) - logits[np.arange(len(y)), y])
    loss += .5 * np.sum(precision * theta ** 2)
    expected = np.einsum('nc,nck->nk', p, z)
    gradient = (expected - z[np.arange(len(y)), y]).sum(axis=0) + precision * theta
    hessian = (np.einsum('nc,nci,ncj->ij', p, z, z)
               - expected.T @ expected + np.diag(precision))
    return float(loss), gradient, hessian


class BayesianOutcomeModel:
    def __init__(self, draws=4096, seed=4420):
        self.draws = draws
        self.seed = seed

    def fit(self, frame):
        x = frame[FEATURES].to_numpy(dtype=float)
        if not np.isfinite(x).all() or not len(x):
            raise ValueError('Training features must be finite and nonempty.')
        if not frame.target.isin(LABELS).all():
            raise ValueError('Unrecognized outcome label.')
        y = np.array([LABELS.index(value) for value in frame.target])
        # RMS scaling, without centering, preserves exact team-swap symmetry.
        self.scale = np.sqrt(np.mean(x ** 2, axis=0))
        self.scale[self.scale < 1e-12] = 1
        z = design(x / self.scale)
        self.prior_sd = np.array([1.] * 5 + [1.5, 1.])
        precision = 1 / self.prior_sd ** 2
        result = minimize(lambda theta: objective(theta, z, y, precision)[:2],
                          np.zeros(7), jac=True,
                          hess=lambda theta: objective(theta, z, y, precision)[2],
                          method='trust-exact', options={'gtol': 1e-7, 'maxiter': 500})
        _, gradient, hessian = objective(result.x, z, y, precision)
        norm = float(np.max(np.abs(gradient)))
        eigenvalues = np.linalg.eigvalsh(hessian)
        if norm > 1e-5 or eigenvalues.min() <= 0:
            raise RuntimeError(f'Posterior mode/Hessian check failed: gradient={norm}.')
        self.mode = result.x
        self.covariance = np.linalg.inv(hessian)
        rng = np.random.default_rng(self.seed)
        self.posterior_draws = rng.multivariate_normal(self.mode, self.covariance, size=self.draws)
        self.diagnostics = {'optimizer_success': bool(result.success), 'optimizer_message': str(result.message),
                            'max_absolute_gradient': norm, 'minimum_hessian_eigenvalue': float(eigenvalues.min()),
                            'hessian_condition_number': float(eigenvalues.max() / eigenvalues.min()),
                            'training_matches': len(frame), 'parameters': 7, 'posterior_draws': self.draws,
                            'inference': 'Laplace Gaussian approximation; not MCMC', 'seed': self.seed}
        return self

    def samples(self, frame, prior=False):
        x = frame[FEATURES].to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ValueError('Prediction features must be finite.')
        theta = self.posterior_draws
        if prior:
            theta = np.random.default_rng(self.seed + 1).normal(size=(self.draws, 7)) * self.prior_sd
        logits = np.einsum('nck,dk->dnc', design(x / self.scale), theta)
        return softmax(logits, axis=2)

    def predict(self, frame):
        samples = self.samples(frame)
        return samples.mean(axis=0), np.quantile(samples, .05, axis=0), np.quantile(samples, .95, axis=0)

    def save(self, path):
        np.savez_compressed(path, mode=self.mode, covariance=self.covariance, scale=self.scale,
                            prior_sd=self.prior_sd, posterior_draws=self.posterior_draws,
                            seed=np.array(self.seed), features=np.array(FEATURES), labels=np.array(LABELS))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            if list(saved['features']) != FEATURES or list(saved['labels']) != LABELS:
                raise ValueError('Model feature/label schema mismatch.')
            model = cls(draws=len(saved['posterior_draws']), seed=int(saved['seed']))
            for key in ['mode', 'covariance', 'scale', 'prior_sd', 'posterior_draws']:
                setattr(model, key, saved[key].copy())
        return model
