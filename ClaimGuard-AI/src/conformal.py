import numpy as np


class SplitConformal:
    def __init__(self, alpha=0.10):
        self.alpha = alpha

    def fit(self, p1, y):
        p1, y = np.asarray(p1), np.asarray(y)
        scores = 1 - np.where(y == 1, p1, 1 - p1)
        level = min(1.0, np.ceil((len(scores) + 1) * (1 - self.alpha)) / len(scores))
        self.qhat_ = float(np.quantile(scores, level, method="higher"))
        return self

    def predict_sets(self, p1):
        p1 = np.asarray(p1)
        in0 = p1 <= self.qhat_
        in1 = (1 - p1) <= self.qhat_
        return np.stack([in0, in1], axis=1)

    def coverage(self, p1, y):
        sets = self.predict_sets(p1)
        y = np.asarray(y).astype(int)
        return float(sets[np.arange(len(y)), y].mean())
