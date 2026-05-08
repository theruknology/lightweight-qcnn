"""PCA compressor: standardize then reduce to n_qubits dims, scaled to [-1, 1].

CRITICAL: fit on TRAIN only. Calling .transform on test/val applies frozen params.
Output range guaranteed in [-1, 1] so downstream angle-encoding sees theta = pi*x in [-pi, pi].
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


@dataclass
class FittedReducer:
    scaler: StandardScaler
    pca: PCA
    n_components: int
    train_max_abs: np.ndarray  # per-component scaling to map into [-1, 1]


class PCAReducer:
    """Standardize -> PCA -> per-component min-max into [-1, 1]."""

    def __init__(self, n_components: int = 8):
        if n_components < 1 or n_components > 8:
            raise ValueError("n_components must be in [1, 8] for QCNN constraint")
        self.n_components = n_components
        self._fitted: FittedReducer | None = None

    def fit(self, X_train: np.ndarray) -> "PCAReducer":
        if X_train.ndim != 2:
            raise ValueError("X_train must be 2D")
        if X_train.shape[1] < self.n_components:
            raise ValueError(
                f"Input has {X_train.shape[1]} features, need >= {self.n_components}"
            )
        scaler = StandardScaler().fit(X_train)
        Xs = scaler.transform(X_train)
        pca = PCA(n_components=self.n_components, random_state=0).fit(Xs)
        Xp = pca.transform(Xs)
        max_abs = np.max(np.abs(Xp), axis=0)
        max_abs = np.where(max_abs < 1e-12, 1.0, max_abs)
        self._fitted = FittedReducer(scaler, pca, self.n_components, max_abs)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self._fitted is None:
            raise RuntimeError("Reducer not fit. Call .fit on TRAIN data first.")
        Xs = self._fitted.scaler.transform(X)
        Xp = self._fitted.pca.transform(Xs)
        Xn = Xp / self._fitted.train_max_abs
        # Test data may exceed train range; clip into [-1, 1].
        return np.clip(Xn, -1.0, 1.0).astype(np.float64)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)

    def save(self, scaler_path: str, pca_path: str) -> None:
        """Pickle the scaler and PCA (with train_max_abs bundled inside the PCA file)."""
        if self._fitted is None:
            raise RuntimeError("Reducer not fit; nothing to save.")
        os.makedirs(os.path.dirname(scaler_path) or ".", exist_ok=True)
        os.makedirs(os.path.dirname(pca_path) or ".", exist_ok=True)
        with open(scaler_path, "wb") as f:
            pickle.dump(self._fitted.scaler, f)
        with open(pca_path, "wb") as f:
            pickle.dump(
                {"pca": self._fitted.pca,
                 "train_max_abs": self._fitted.train_max_abs,
                 "n_components": self._fitted.n_components},
                f,
            )

    @classmethod
    def load(cls, scaler_path: str, pca_path: str) -> "PCAReducer":
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        with open(pca_path, "rb") as f:
            blob = pickle.load(f)
        r = cls(n_components=int(blob["n_components"]))
        r._fitted = FittedReducer(
            scaler=scaler,
            pca=blob["pca"],
            n_components=int(blob["n_components"]),
            train_max_abs=np.asarray(blob["train_max_abs"]),
        )
        return r
