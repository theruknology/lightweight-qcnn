"""Tests for src.quantum.qcnn_circuit and src.quantum.qcnn_model."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pennylane as qml
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.quantum.qcnn_circuit import (  # noqa: E402
    N_PARAMS,
    N_QUBITS,
    WEIGHT_SHAPES,
    qcnn_circuit,
)
from src.quantum.qcnn_model import QCNNModel  # noqa: E402


@pytest.fixture(autouse=True)
def _float64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _make_qnode():
    dev = qml.device("default.qubit", wires=N_QUBITS)
    return qml.QNode(qcnn_circuit, dev, interface="torch", diff_method="backprop")


def _zero_weights():
    return {name: torch.zeros(shape, dtype=torch.float64)
            for name, shape in WEIGHT_SHAPES.items()}


def test_n_qubits_constant_is_eight():
    assert N_QUBITS == 8


def test_circuit_runs_and_returns_scalar_in_range():
    qnode = _make_qnode()
    x = torch.zeros(N_QUBITS, dtype=torch.float64)
    weights = _zero_weights()
    out = qnode(x, **weights)
    val = float(out)
    assert -1.0 - 1e-9 <= val <= 1.0 + 1e-9


def test_circuit_runs_with_random_inputs_and_weights():
    qnode = _make_qnode()
    rng = np.random.default_rng(0)
    x = torch.tensor(rng.uniform(-1.0, 1.0, size=N_QUBITS), dtype=torch.float64)
    weights = {
        name: torch.tensor(rng.uniform(-np.pi, np.pi, size=shape), dtype=torch.float64)
        for name, shape in WEIGHT_SHAPES.items()
    }
    out = qnode(x, **weights)
    val = float(out)
    assert np.isfinite(val)
    assert -1.0 - 1e-9 <= val <= 1.0 + 1e-9


def test_model_forward_shape_and_range():
    model = QCNNModel().double()
    x = torch.zeros((4, N_QUBITS), dtype=torch.float64)
    p = model(x)
    assert p.shape == (4,)
    assert p.dtype == torch.float64
    p_np = p.detach().numpy()
    assert np.all(p_np >= 0.0 - 1e-9)
    assert np.all(p_np <= 1.0 + 1e-9)


def test_model_forward_random_batch():
    torch.manual_seed(0)
    model = QCNNModel().double()
    rng = np.random.default_rng(123)
    x = torch.tensor(rng.uniform(-1.0, 1.0, size=(3, N_QUBITS)), dtype=torch.float64)
    p = model(x)
    assert p.shape == (3,)
    assert torch.all(torch.isfinite(p))
    assert torch.all(p >= 0.0 - 1e-9)
    assert torch.all(p <= 1.0 + 1e-9)


def test_model_backward_populates_grads():
    torch.manual_seed(0)
    model = QCNNModel().double()
    rng = np.random.default_rng(7)
    x = torch.tensor(rng.uniform(-1.0, 1.0, size=(2, N_QUBITS)), dtype=torch.float64)
    target = torch.tensor([1.0, 0.0], dtype=torch.float64)

    p = model(x)
    # BCE-style loss, clamped for safety.
    eps = 1e-7
    loss = -(target * torch.log(p.clamp(eps, 1 - eps))
             + (1 - target) * torch.log((1 - p).clamp(eps, 1 - eps))).mean()
    loss.backward()

    n_params_seen = 0
    for name, param in model.named_parameters():
        assert param.requires_grad, f"{name} is not trainable"
        assert param.grad is not None, f"{name} got no gradient"
        assert torch.all(torch.isfinite(param.grad)), f"{name} grad has NaN/inf"
        n_params_seen += param.numel()

    assert n_params_seen == N_PARAMS


def test_total_trainable_param_count():
    model = QCNNModel().double()
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[QCNN] total trainable parameters = {total}")
    assert total == N_PARAMS
    assert 12 <= total <= 60
