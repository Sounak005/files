"""
Three anomaly detection approaches, all with a common interface:
    fit_predict(X) -> array of 0/1 (1 = anomaly)

1. Z-Score           - simple statistical baseline (per-feature, combined)
2. IQR (Tukey fence) - robust statistical baseline
3. Isolation Forest   - tree-based, isolates anomalies via random splits
4. Local Outlier Factor - density-based, flags points in sparse regions
"""

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


class ZScoreDetector:
    """Flags a row as anomalous if ANY feature's |z-score| exceeds threshold."""

    def __init__(self, threshold: float = 3.0):
        self.threshold = threshold

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0] = 1e-9
        z = np.abs((X - mean) / std)
        return (z.max(axis=1) > self.threshold).astype(int)


class IQRDetector:
    """Flags a row as anomalous if ANY feature falls outside Tukey's fences."""

    def __init__(self, k: float = 1.5):
        self.k = k

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        q1 = np.percentile(X, 25, axis=0)
        q3 = np.percentile(X, 75, axis=0)
        iqr = q3 - q1
        lower = q1 - self.k * iqr
        upper = q3 + self.k * iqr
        outside = (X < lower) | (X > upper)
        return outside.any(axis=1).astype(int)


class IsolationForestDetector:
    """Tree-ensemble method: anomalies are isolated in fewer splits."""

    def __init__(self, contamination: float = 0.03, random_state: int = 42):
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=200,
            random_state=random_state,
        )
        self.scaler = StandardScaler()

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.fit_transform(X)
        preds = self.model.fit_predict(Xs)   # -1 = anomaly, 1 = normal
        return (preds == -1).astype(int)

    def scores(self, X: np.ndarray) -> np.ndarray:
        """Lower score = more anomalous. Useful for ranking."""
        Xs = self.scaler.transform(X)
        return self.model.decision_function(Xs)


class LOFDetector:
    """Density-based method: flags points in locally sparse regions."""

    def __init__(self, contamination: float = 0.03, n_neighbors: int = 20):
        self.model = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
        self.scaler = StandardScaler()

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.fit_transform(X)
        preds = self.model.fit_predict(Xs)   # -1 = anomaly, 1 = normal
        return (preds == -1).astype(int)
