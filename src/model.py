"""One estimator family: multinomial Logistic Regression, with A/B symmetry."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, LABELS


def fit_model(data, c):
    x = data[FEATURES]
    y = data.target
    # Mirror only inside a training fold; a match never crosses data partitions.
    x_aug = pd.concat([x, -x], ignore_index=True)
    y_aug = pd.concat([y, y.map({'A_win': 'B_win', 'B_win': 'A_win', 'Draw': 'Draw'})], ignore_index=True)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=c, solver='newton-cg', max_iter=2000, random_state=42))
    model.fit(x_aug, y_aug)
    return model


def probabilities(model, x):
    x = x[FEATURES]
    order = [list(model.classes_).index(label) for label in LABELS]
    forward = model.predict_proba(x)[:, order]
    reverse = model.predict_proba(-x)[:, order][:, [1, 0, 2]]
    return (forward + reverse) / 2


def empirical_prior(data):
    draw = float((data.target == 'Draw').mean())
    # Symmetric class-frequency reference; this is not a second learned model.
    return np.array([(1-draw)/2, (1-draw)/2, draw])
