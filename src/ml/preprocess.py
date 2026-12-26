"""Preprocessing for the hand-written linear model.

Median imputation + missing indicators + weighted standardisation.  The tree
models handle missing values natively and do not use this preprocessor.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RidgePreprocessor:
    medians_: np.ndarray | None = None
    indicator_idx_: np.ndarray | None = None
    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None
    feature_names_: list[str] = field(default_factory=list)
    expanded_names_: list[str] = field(default_factory=list)

    def fit(self, X: np.ndarray, feature_names: list[str], sample_weight: np.ndarray | None = None) -> "RidgePreprocessor":
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        self.feature_names_ = list(feature_names)
        med = np.nanmedian(X, axis=0)
        # Columns that are entirely missing in train -> 0 (they become pure indicators).
        med = np.where(np.isnan(med), 0.0, med)
        self.medians_ = med
        missing_any = np.isnan(X).any(axis=0)
        self.indicator_idx_ = np.where(missing_any)[0]
        Xf = np.where(np.isnan(X), med, X)
        w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        w = w / np.mean(w)
        mean = np.sum(Xf * w[:, None], axis=0) / np.sum(w)
        var = np.sum(((Xf - mean) ** 2) * w[:, None], axis=0) / np.sum(w)
        std = np.sqrt(np.maximum(var, 1e-8))
        self.mean_ = mean
        self.std_ = std
        self.expanded_names_ = list(feature_names) + [f"missing__{feature_names[i]}" for i in self.indicator_idx_]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.medians_ is None or self.mean_ is None:
            raise RuntimeError("RidgePreprocessor is not fitted")
        nan_mask = np.isnan(X)
        Xf = np.where(nan_mask, self.medians_, X)
        ind = nan_mask[:, self.indicator_idx_].astype(float) if len(self.indicator_idx_) else np.empty((len(X), 0))
        Z = (Xf - self.mean_) / self.std_
        return np.hstack([Z, ind])

    def fit_transform(self, X: np.ndarray, feature_names: list[str], sample_weight: np.ndarray | None = None) -> np.ndarray:
        self.fit(X, feature_names, sample_weight)
        return self.transform(X)
