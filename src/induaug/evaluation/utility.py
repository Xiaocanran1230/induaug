"""Run-level downstream utility predictor.

The predictor uses aggregate run metadata and observed metric deltas.  It must
not ingest individual gold-set images or labels, which keeps the sealed test
set outside candidate generation and visual-quality gates.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class RunLevelUtilityPredictor:
    def __init__(self, alpha: float = 1.0, positive_scale_points: float = 5.0):
        self.alpha = alpha
        self.positive_scale_points = positive_scale_points
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        self.is_fitted = False

    def fit(
        self, run_features: np.ndarray, observed_delta_points: np.ndarray
    ) -> "RunLevelUtilityPredictor":
        features = np.asarray(run_features, dtype=np.float64)
        targets = np.asarray(observed_delta_points, dtype=np.float64).reshape(-1)
        if features.ndim != 2 or features.shape[0] != targets.shape[0]:
            raise ValueError("run_features and observed deltas have incompatible shapes")
        if len(targets) < 6:
            raise ValueError(
                "at least six completed runs are required before fitting utility prediction"
            )
        self.model.fit(features, targets)
        self.is_fitted = True
        return self

    def predict_delta(self, run_features: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("utility predictor is not fitted")
        return np.asarray(
            self.model.predict(np.asarray(run_features, dtype=np.float64)), dtype=np.float64
        )

    def predict_score(self, run_features: np.ndarray) -> np.ndarray:
        delta = self.predict_delta(run_features)
        scale = max(1e-6, float(self.positive_scale_points))
        return 1.0 / (1.0 + np.exp(-delta / scale * 3.0))
