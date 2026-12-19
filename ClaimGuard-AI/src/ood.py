import numpy as np
from sklearn.ensemble import IsolationForest


class ClaimOOD:
    def __init__(self, contamination="auto", seed=42):
        self.model = IsolationForest(contamination=contamination, random_state=seed)
        self.threshold_ = None

    def fit(self, X):
        self.model.fit(X)
        scores = self.model.score_samples(X)
        self.threshold_ = float(np.quantile(scores, 0.05))
        return self

    def score(self, X):
        return self.model.score_samples(X)

    def is_ood(self, X):
        return self.score(X) < self.threshold_
