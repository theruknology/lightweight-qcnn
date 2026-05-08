"""Tests for classical baselines and FedAvg trainer."""
from __future__ import annotations

import numpy as np
import torch

from src.baselines.classical_cnn import ClassicalCNN
from src.baselines.classical_fed import ClassicalFedTrainer, fedavg_state_dicts


def _make_synthetic_shards(n_clients: int = 3, n_per_client: int = 40, n_features: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    shards = []
    for cid in range(n_clients):
        X = rng.uniform(-1.0, 1.0, size=(n_per_client, n_features)).astype(np.float64)
        # Balanced labels so neither class dominates and the test is deterministic-ish.
        y = np.array([0, 1] * (n_per_client // 2), dtype=np.int64)
        rng.shuffle(y)
        shards.append({
            "client_id": cid,
            "X_train": X,
            "y_train": y,
            "X_val": X[:8],
            "y_val": y[:8],
            "dominant_class": "Normal" if cid % 2 == 0 else "DDoS",
            "class_counts": {"Normal": int((y == 0).sum()), "DDoS": int((y == 1).sum())},
        })
    return shards


# ---------------- ClassicalCNN ---------------- #

def test_classical_cnn_param_count_in_budget():
    model = ClassicalCNN(n_features=8)
    n = model.count_parameters()
    assert 20 <= n <= 30, f"ClassicalCNN must have 20..30 params, got {n}"


def test_classical_cnn_forward_shape_and_range():
    model = ClassicalCNN(n_features=8)
    x = torch.rand(4, 8, dtype=torch.float64) * 2 - 1
    y = model(x)
    assert y.shape == (4,), f"Expected (4,), got {y.shape}"
    assert torch.all(y >= 0) and torch.all(y <= 1), "Outputs must be probabilities in [0, 1]"


def test_classical_cnn_backprop_populates_grads():
    model = ClassicalCNN(n_features=8)
    x = torch.rand(4, 8, dtype=torch.float64) * 2 - 1
    target = torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float64)
    prob = model(x).clamp(1e-7, 1 - 1e-7)
    loss = torch.nn.functional.binary_cross_entropy(prob, target)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"No grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"


# ---------------- FedAvg ---------------- #

def test_fedavg_elementwise_mean():
    m1 = ClassicalCNN()
    m2 = ClassicalCNN()
    # Set known parameter values.
    with torch.no_grad():
        for p in m1.parameters():
            p.fill_(1.0)
        for p in m2.parameters():
            p.fill_(3.0)
    averaged = fedavg_state_dicts([m1.state_dict(), m2.state_dict()])
    for k, v in averaged.items():
        assert torch.allclose(v, torch.full_like(v, 2.0)), f"FedAvg incorrect for {k}"


def test_classical_fed_trainer_runs_one_round():
    shards = _make_synthetic_shards()
    trainer = ClassicalFedTrainer(
        model_factory=lambda: ClassicalCNN(n_features=8),
        shards=shards,
        lr=1e-2,
        local_epochs=1,
        batch_size=8,
    )
    info = trainer.train_round()
    assert info["n_clients_aggregated"] == float(len(shards))
    assert info["n_clients_skipped"] == 0.0
    assert np.isfinite(info["mean_local_loss"])
    # Evaluate end-to-end.
    X_test = np.concatenate([s["X_val"] for s in shards], axis=0)
    y_test = np.concatenate([s["y_val"] for s in shards], axis=0)
    metrics = trainer.evaluate(X_test, y_test)
    for k in ("accuracy", "f1", "auroc", "aupr", "false_alarm_rate"):
        assert k in metrics
