import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def _logit(p):
    p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


class Calibrator:
    def __init__(self, method="platt"):
        self.method = method

    def fit(self, p_raw, y):
        if self.method == "platt":
            self.model = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p_raw), y)
        else:
            self.model = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_raw, y)
        return self

    def predict(self, p_raw):
        p_raw = np.asarray(p_raw)
        if self.method == "platt":
            return self.model.predict_proba(_logit(p_raw))[:, 1]
        return self.model.predict(p_raw)


def brier(y, p):
    return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))


def ece(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & (p <= edges[i + 1] if i == bins - 1 else p < edges[i + 1])
        if mask.any():
            total += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(total)
