import joblib
import numpy as np
import pandas as pd

from . import config as C


class InputError(ValueError):
    pass


class ClaimGuardPipeline:
    def __init__(self, models_dir=None):
        d = models_dir or C.MODELS_DIR
        self.model = joblib.load(d / "best_model.joblib")
        self.calibrator = joblib.load(d / "calibrator.joblib")
        self.conformal = joblib.load(d / "conformal.joblib")
        self.ood = joblib.load(d / "ood.joblib")
        self.features = joblib.load(d / "feature_config.joblib")
        self.threshold = float(joblib.load(d / "threshold.joblib"))

    @staticmethod
    def validate(X, features):
        if len(X) == 0:
            raise InputError("At least one claim row is required.")
        missing = [c for c in features if c not in X.columns]
        if missing:
            raise InputError(f"Missing required columns: {', '.join(missing)}")
        X = X[features].copy()
        for c in X.select_dtypes(include=["number"]).columns:
            if X[c].isna().any():
                X[c] = X[c].fillna(X[c].median()) if X[c].notna().any() else 0
        return X

    def predict(self, X):
        X = self.validate(X, self.features)
        raw = self.model.predict_proba(X)[:, 1]
        calibrated = self.calibrator.predict(raw)
        sets = self.conformal.predict_sets(calibrated)
        transformed = self.model.named_steps["preprocessor"].transform(X)
        ood_flags = self.ood.is_ood(transformed)
        decisions = []
        sets_text = []
        for p, s, ood in zip(calibrated, sets, ood_flags):
            if ood:
                decision = "Unknown"
            elif s.sum() == 0:
                decision = "Unknown"
            elif s.sum() == 2:
                decision = "Needs Manual Review"
            elif s[1]:
                decision = "High Risk"
            else:
                decision = "Low Risk"
            decisions.append(decision)
            names = [C.CLASS_NAMES[0], C.CLASS_NAMES[1]]
            sets_text.append(", ".join(names[i] for i in range(2) if s[i]) or "{}")
        return pd.DataFrame({
            "fraud_probability": calibrated,
            "legitimate_probability": 1 - calibrated,
            "risk_decision": decisions,
            "conformal_set": sets_text,
            "ood_flag": ood_flags,
            "threshold": self.threshold,
            "selected_by_threshold": (calibrated >= self.threshold),
        }, index=X.index)
