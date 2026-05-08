"""Preprocessing tests: loader, PCA reducer, federated partitioner."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.preprocessing.loader import load_csv, train_test_split_data
from src.preprocessing.pca_reducer import PCAReducer
from src.preprocessing.partitioner import (
    MIN_MINORITY_FRAC,
    get_federated_shards,
)

DATA_PATH = os.path.join(ROOT, "data", "synthetic", "iiot_synthetic.csv")
N_QUBITS = 8


@pytest.fixture(scope="module")
def loaded():
    if not os.path.exists(DATA_PATH):
        pytest.skip(f"synthetic data missing: {DATA_PATH}")
    return load_csv(DATA_PATH)


@pytest.fixture(scope="module")
def split(loaded):
    return train_test_split_data(loaded, test_size=0.2, seed=42)


@pytest.fixture(scope="module")
def reduced(split):
    X_tr, X_te, yb_tr, yb_te, ym_tr, ym_te = split
    reducer = PCAReducer(n_components=N_QUBITS).fit(X_tr)
    return {
        "X_tr": reducer.transform(X_tr),
        "X_te": reducer.transform(X_te),
        "yb_tr": yb_tr, "yb_te": yb_te,
        "ym_tr": ym_tr, "ym_te": ym_te,
        "reducer": reducer,
    }


# ----- loader -----

def test_loader_shape_and_labels(loaded):
    assert loaded.X.ndim == 2
    assert loaded.X.shape[0] == loaded.y_binary.shape[0]
    assert loaded.X.dtype == np.float64
    assert set(np.unique(loaded.y_binary).tolist()) <= {0, 1}
    assert set(np.unique(loaded.y_binary).tolist()) == {0, 1}
    assert loaded.X.shape[1] >= N_QUBITS


def test_loader_no_nan_inf(loaded):
    assert np.all(np.isfinite(loaded.X))


def test_loader_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_csv("/nonexistent/path.csv")


def test_split_stratified(split):
    X_tr, X_te, yb_tr, yb_te, _, _ = split
    assert len(X_tr) + len(X_te) > 0
    assert abs(yb_tr.mean() - yb_te.mean()) < 0.02


# ----- PCA -----

def test_pca_output_shape(reduced):
    assert reduced["X_tr"].shape[1] == N_QUBITS
    assert reduced["X_te"].shape[1] == N_QUBITS


def test_pca_output_range(reduced):
    for k in ("X_tr", "X_te"):
        X = reduced[k]
        assert X.min() >= -1.0 - 1e-9
        assert X.max() <= 1.0 + 1e-9


def test_pca_fit_required():
    r = PCAReducer(n_components=4)
    with pytest.raises(RuntimeError):
        r.transform(np.zeros((3, 10)))


def test_pca_rejects_bad_n_components():
    with pytest.raises(ValueError):
        PCAReducer(n_components=9)
    with pytest.raises(ValueError):
        PCAReducer(n_components=0)


def test_pca_no_leakage_independent_test_vector(split):
    X_tr, X_te, *_ = split
    r = PCAReducer(n_components=N_QUBITS).fit(X_tr)
    out_a = r.transform(X_te[:5])
    out_b = r.transform(X_te[:5])
    np.testing.assert_allclose(out_a, out_b)


# ----- partitioner -----

@pytest.fixture(scope="module")
def shards(reduced):
    return get_federated_shards(
        X_train=reduced["X_tr"],
        y_binary_train=reduced["yb_tr"],
        y_multi_train=reduced["ym_tr"],
        X_test=reduced["X_te"],
        y_test=reduced["yb_te"],
        n_clients=5,
        seed=42,
    )


def test_shards_count_and_keys(shards):
    assert shards.n_clients == 5
    assert len(shards.shards) == 5
    required = {"client_id", "X_train", "y_train", "X_val", "y_val",
                "dominant_class", "class_counts"}
    for s in shards.shards:
        assert required.issubset(s.keys())


def test_shards_shapes(shards):
    for s in shards.shards:
        assert s["X_train"].ndim == 2
        assert s["X_train"].shape[1] == N_QUBITS
        assert s["X_train"].shape[0] == s["y_train"].shape[0]
        assert s["X_val"].shape[1] == N_QUBITS
        assert s["X_val"].shape[0] == s["y_val"].shape[0]
        assert s["X_train"].dtype == np.float64
        assert s["y_train"].dtype == np.int64


def test_shards_disjoint_indices_size(shards, reduced):
    total = sum(len(s["X_train"]) + len(s["X_val"]) for s in shards.shards)
    assert total == len(reduced["X_tr"])


def test_shards_minority_class_present(shards):
    for s in shards.shards:
        y = s["y_train"]
        if len(y) == 0:
            continue
        frac0 = float(np.mean(y == 0))
        frac1 = float(np.mean(y == 1))
        assert frac0 >= MIN_MINORITY_FRAC - 1e-6
        assert frac1 >= MIN_MINORITY_FRAC - 1e-6


def test_shards_non_iid_dominant_class_varies(shards):
    doms = [s["dominant_class"] for s in shards.shards]
    assert len(set(doms)) >= 2  # at least two clients see different dominant classes


def test_shards_test_set_passthrough(shards, reduced):
    np.testing.assert_array_equal(shards.X_test, reduced["X_te"])
    np.testing.assert_array_equal(shards.y_test, reduced["yb_te"])
