"""Tests for FederatedServer + fedavg correctness + simulation loop."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.federated.client import LocalUpdate
from src.federated.server import FederatedServer, fedavg
from src.federated.simulation import run_simulation


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(8, 1)

    def forward(self, x):
        return torch.sigmoid(self.lin(x)).squeeze(-1)


def _make_update(cid: int, value: float, n: int = 10) -> LocalUpdate:
    sd = {
        "lin.weight": torch.full((1, 8), value, dtype=torch.float64),
        "lin.bias": torch.full((1,), value, dtype=torch.float64),
    }
    return LocalUpdate(client_id=cid, state_dict=sd, n_samples=n, last_loss=0.5)


# ----- fedavg correctness -----

def test_fedavg_simple_mean():
    updates = [_make_update(0, 1.0, n=5), _make_update(1, 3.0, n=5)]
    avg, skipped = fedavg(updates, weighted=True)
    assert skipped == []
    assert torch.allclose(avg["lin.weight"], torch.full((1, 8), 2.0, dtype=torch.float64))
    assert torch.allclose(avg["lin.bias"], torch.full((1,), 2.0, dtype=torch.float64))


def test_fedavg_weighted_by_samples():
    # 1.0 with weight 1, 3.0 with weight 3 -> weighted mean = 2.5
    updates = [_make_update(0, 1.0, n=1), _make_update(1, 3.0, n=3)]
    avg, _ = fedavg(updates, weighted=True)
    assert torch.allclose(avg["lin.bias"], torch.full((1,), 2.5, dtype=torch.float64))


def test_fedavg_unweighted():
    updates = [_make_update(0, 1.0, n=1), _make_update(1, 3.0, n=99)]
    avg, _ = fedavg(updates, weighted=False)
    assert torch.allclose(avg["lin.bias"], torch.full((1,), 2.0, dtype=torch.float64))


def test_fedavg_skips_nan_clients():
    nan_upd = LocalUpdate(client_id=2, state_dict=None, n_samples=10, last_loss=float("nan"))
    updates = [_make_update(0, 1.0), _make_update(1, 3.0), nan_upd]
    avg, skipped = fedavg(updates, weighted=True)
    assert skipped == [2]
    assert torch.allclose(avg["lin.bias"], torch.full((1,), 2.0, dtype=torch.float64))


def test_fedavg_all_diverged_raises():
    updates = [LocalUpdate(0, None, 5, float("nan")) for _ in range(3)]
    with pytest.raises(RuntimeError):
        fedavg(updates)


# ----- FederatedServer -----

def test_server_aggregate_loads_into_global_model():
    server = FederatedServer(TinyModel)
    updates = [_make_update(0, 1.0, n=5), _make_update(1, 3.0, n=5)]
    skipped = server.aggregate(updates, weighted=True)
    assert skipped == []
    sd = server.global_model.state_dict()
    assert torch.allclose(sd["lin.weight"], torch.full((1, 8), 2.0, dtype=torch.float64))


def test_server_evaluate_returns_metrics():
    server = FederatedServer(TinyModel)
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(50, 8))
    y = (X.sum(axis=1) > 0).astype(np.int64)
    m = server.evaluate(X, y)
    for k in ("accuracy", "f1", "auroc", "aupr", "false_alarm_rate"):
        assert k in m


# ----- end-to-end simulation -----

def _make_shard(client_id=0, n=64, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, 8)).astype(np.float64)
    y = (X.sum(axis=1) > 0).astype(np.int64)
    n_val = max(2, n // 5)
    return {
        "client_id": client_id,
        "X_train": X[n_val:],
        "y_train": y[n_val:],
        "X_val": X[:n_val],
        "y_val": y[:n_val],
        "dominant_class": "Normal",
        "class_counts": {"Normal": int((y == 0).sum()), "Attack": int((y == 1).sum())},
    }


def test_run_simulation_end_to_end():
    shards = [_make_shard(client_id=i, seed=i) for i in range(3)]
    rng = np.random.default_rng(99)
    X_test = rng.uniform(-1, 1, size=(40, 8))
    y_test = (X_test.sum(axis=1) > 0).astype(np.int64)
    server, logs = run_simulation(
        shards=shards,
        model_factory=TinyModel,
        n_rounds=2,
        lr=5e-2,
        local_epochs=1,
        batch_size=16,
        X_test=X_test,
        y_test=y_test,
    )
    assert len(logs) == 2
    for log in logs:
        assert log.n_aggregated == 3
        assert log.n_skipped == 0
        assert np.isfinite(log.mean_local_loss)
        assert "accuracy" in log.test_metrics
