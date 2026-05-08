"""Tests for FederatedClient: local training, NaN handling, eval."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.federated.client import FederatedClient, LocalUpdate, MAX_BATCH_SIZE


class TinyModel(nn.Module):
    """8-input -> sigmoid scalar; ~10 params, fast for tests."""
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(8, 1)

    def forward(self, x):
        return torch.sigmoid(self.lin(x)).squeeze(-1)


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


def test_client_train_one_round_returns_update():
    shard = _make_shard()
    c = FederatedClient(0, shard, TinyModel, lr=1e-2, local_epochs=1, batch_size=16)
    upd = c.train_one_round()
    assert isinstance(upd, LocalUpdate)
    assert upd.state_dict is not None
    assert upd.client_id == 0
    assert upd.n_samples == len(shard["y_train"])
    assert np.isfinite(upd.last_loss)


def test_client_params_actually_change():
    shard = _make_shard(seed=1)
    c = FederatedClient(0, shard, TinyModel, lr=5e-2, local_epochs=2)
    before = {k: v.detach().clone() for k, v in c.model.state_dict().items()}
    c.train_one_round()
    after = c.model.state_dict()
    moved = any(not torch.allclose(before[k], after[k]) for k in before)
    assert moved, "Local training did not change any parameter."


def test_client_set_params_overwrites():
    shard = _make_shard(seed=2)
    c = FederatedClient(0, shard, TinyModel)
    new_state = {k: torch.zeros_like(v) for k, v in c.model.state_dict().items()}
    c.set_params(new_state)
    for k, v in c.model.state_dict().items():
        assert torch.allclose(v, torch.zeros_like(v))


def test_client_batch_size_capped():
    shard = _make_shard()
    c = FederatedClient(0, shard, TinyModel, batch_size=999)
    assert c.batch_size == MAX_BATCH_SIZE


def test_client_evaluate_local_returns_keys():
    shard = _make_shard()
    c = FederatedClient(0, shard, TinyModel)
    m = c.evaluate_local()
    assert set(m.keys()) == {"val_loss", "val_acc"}
    assert 0.0 <= m["val_acc"] <= 1.0
    assert np.isfinite(m["val_loss"])


def test_client_handles_nan_loss():
    """If model output collapses to constants outside [0,1], should not crash."""
    class NaNModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
        def forward(self, x):
            # Return tensor with NaN to trigger NaN-loss path.
            return torch.full((x.shape[0],), float("nan"), dtype=torch.float64) + 0 * self.p

    shard = _make_shard()
    c = FederatedClient(0, shard, NaNModel, local_epochs=1)
    upd = c.train_one_round()
    assert upd.state_dict is None
    assert np.isnan(upd.last_loss)


def test_client_rejects_missing_shard_keys():
    with pytest.raises(ValueError):
        FederatedClient(0, {}, TinyModel)
