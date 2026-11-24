"""Bayesian multinomial logistic regression; Gaussian Laplace approximation."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from .data import FEATURES, LABELS, partner

PARAMETERS = [f'{outcome}_vs_draw:{feature}' for feature in FEATURES + ['intercept']
              for outcome in ['team1', 'team2']]


def objective(theta, x, y, precision, hessian=False):
    pair = x @ theta.reshape(x.shape[1], 2)
    logits = np.column_stack([pair[:, 0], np.zeros(len(x)), pair[:, 1]])
    p = softmax(logits, axis=1)
    if hessian:
        h = np.empty((x.shape[1], 2, x.shape[1], 2))
        h[:, 0, :, 0] = x.T @ ((p[:, 0] * (1-p[:, 0]))[:, None] * x)
        h[:, 1, :, 1] = x.T @ ((p[:, 2] * (1-p[:, 2]))[:, None] * x)
        cross = x.T @ ((-p[:, 0] * p[:, 2])[:, None] * x)
        h[:, 0, :, 1], h[:, 1, :, 0] = cross, cross.T
        return h.reshape(len(theta), len(theta)) + np.diag(precision)
    loss = np.sum(logsumexp(logits, axis=1) - logits[np.arange(len(y)), y])
    gradient = (x.T @ (p[:, [0, 2]] - np.column_stack([y == 0, y == 2]))).ravel()
    return float(loss + .5*np.sum(precision*theta**2)), gradient + precision*theta


class BayesianOutcomeModel:
    def __init__(self, draws=4096, seed=4420):
        if draws < 1:
            raise ValueError('draws must be positive')
        self.draws, self.seed = int(draws), int(seed)

    def standardized(self, frame):
        values = frame[FEATURES].to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite features.')
        return np.column_stack([(values-self.mean)/self.scale, np.ones(len(values))])

    def fit(self, frame, y, neutral):
        y, neutral = np.asarray(y, dtype=int), np.asarray(neutral, dtype=bool)
        if len(frame) != len(y) or len(y) != len(neutral) or not len(y) or not np.isin(y, [0, 1, 2]).all():
            raise ValueError('Invalid training labels or lengths.')
        # Match the MLP scaler, but do not count mirrored copies as independent observations.
        augmented, _ = partner.augment(frame[FEATURES], y, neutral)
        std = partner.Standardizer().fit(augmented)
        self.mean, self.scale = std.mu.copy(), std.sd.copy()
        self.prior_sd = np.repeat([1.0]*len(FEATURES) + [1.5], 2)
        precision = 1/self.prior_sd**2
        x = self.standardized(frame)
        result = minimize(objective, np.zeros(len(PARAMETERS)), args=(x, y, precision),
                          method='trust-exact', jac=True,
                          hess=lambda t, *args: objective(t, *args, hessian=True),
                          options={'gtol': 1e-6, 'maxiter': 200})
        gradient_max = float(np.max(np.abs(result.jac)))
        h = objective(result.x, x, y, precision, hessian=True)
        if gradient_max > 1e-4 or np.linalg.eigvalsh(h).min() <= 0:
            raise RuntimeError(f'MAP fit did not converge: {result.message}; gradient={gradient_max}')
        self.mode = result.x
        self.cov = np.linalg.inv(h)
        self.cov = (self.cov+self.cov.T)/2
        self.posterior = np.random.default_rng(self.seed).multivariate_normal(self.mode, self.cov, size=self.draws)
        self.diagnostics = {'training_matches': len(y), 'likelihood_observations': len(y),
                            'scaler_rows_including_mirrors': len(augmented), 'parameters': len(PARAMETERS),
                            'optimizer_message': str(result.message), 'max_abs_gradient': gradient_max,
                            'minimum_hessian_eigenvalue': float(np.linalg.eigvalsh(h).min()),
                            'posterior': 'Gaussian Laplace approximation', 'draws': self.draws, 'seed': self.seed}
        return self

    @staticmethod
    def _probabilities(x, theta):
        weights = theta.reshape(len(theta), x.shape[1], 2).transpose(1, 0, 2).reshape(x.shape[1], -1)
        pair = (x @ weights).reshape(len(x), len(theta), 2).transpose(1, 0, 2)
        logits = np.zeros((len(theta), len(x), 3))
        logits[:, :, 0], logits[:, :, 2] = pair[:, :, 0], pair[:, :, 1]
        return softmax(logits, axis=2)

    def samples(self, frame, neutral, prior=False):
        neutral = np.asarray(neutral, dtype=bool)
        if len(neutral) != len(frame):
            raise ValueError('Neutral flag length mismatch.')
        theta = (np.random.default_rng(self.seed+1).normal(size=self.posterior.shape)*self.prior_sd
                 if prior else self.posterior)
        p = self._probabilities(self.standardized(frame), theta)
        if neutral.any():
            mirrored, _ = partner.mirror(frame.loc[neutral, FEATURES])
            pm = self._probabilities(self.standardized(mirrored), theta)
            p[:, neutral] = (p[:, neutral]+pm[:, :, ::-1])/2
        return p

    def predict(self, frame, neutral, batch_size=128):
        neutral = np.asarray(neutral, dtype=bool)
        if not len(frame) or len(neutral) != len(frame):
            raise ValueError('Empty prediction input or neutral flag length mismatch.')
        means, lower, upper = [], [], []
        for start in range(0, len(frame), batch_size):
            p = self.samples(frame.iloc[start:start+batch_size], neutral[start:start+batch_size])
            means.append(p.mean(axis=0))
            q = np.quantile(p, [.05, .95], axis=0)
            lower.append(q[0]); upper.append(q[1])
        return np.concatenate(means), np.concatenate(lower), np.concatenate(upper)

    def save(self, path):
        np.savez_compressed(path, schema='aligned_v2', features=FEATURES, labels=LABELS,
                            mean=self.mean, scale=self.scale, prior_sd=self.prior_sd, mode=self.mode,
                            covariance=self.cov, posterior=self.posterior, seed=self.seed)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            if str(z['schema']) != 'aligned_v2' or z['features'].tolist() != FEATURES or z['labels'].tolist() != LABELS:
                raise ValueError('Incompatible model artifact.')
            model = cls(len(z['posterior']), int(z['seed']))
            for name, key in [('mean', 'mean'), ('scale', 'scale'), ('prior_sd', 'prior_sd'),
                              ('mode', 'mode'), ('cov', 'covariance'), ('posterior', 'posterior')]:
                setattr(model, name, z[key].copy())
        return model
