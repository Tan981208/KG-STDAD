from __future__ import annotations

import numpy as np
from sklearn.mixture import GaussianMixture


class ErrorFusionGMM:
    def __init__(self, n_components: int, random_state: int = 42):
        self.model = GaussianMixture(
            n_components=n_components,
            covariance_type="full",
            random_state=random_state,
        )

    def fit(self, errors: np.ndarray) -> None:
        self.model.fit(errors)

    def score_samples(self, errors: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(errors).astype(np.float32)
