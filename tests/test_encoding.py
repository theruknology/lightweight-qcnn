"""Tests for src.quantum.encoding.angle_encode."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pennylane as qml
import pytest
import torch

# Make the project root importable when pytest is run from anywhere.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.quantum.encoding import angle_encode  # noqa: E402


N_WIRES = 4


@pytest.fixture(autouse=True)
def _float64():
    """All tests in this module run with float64 default dtype."""
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _per_wire_z_expvals(x):
    """Build a circuit that encodes x and returns <Z_i> on every wire."""
    dev = qml.device("default.qubit", wires=N_WIRES)

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circuit(inp):
        angle_encode(inp, wires=list(range(N_WIRES)))
        return [qml.expval(qml.PauliZ(i)) for i in range(N_WIRES)]

    return circuit(x)


def test_zero_input_yields_all_plus_one():
    """x = 0 should leave every qubit in |0>, so <Z_i> = +1."""
    x = np.zeros(N_WIRES)
    z = _per_wire_z_expvals(x)
    for zi in z:
        assert math.isclose(float(zi), 1.0, abs_tol=1e-9)


def test_one_input_yields_all_minus_one():
    """x_i = 1 -> RY(pi)|0> = |1> -> <Z_i> = -1."""
    x = np.ones(N_WIRES)
    z = _per_wire_z_expvals(x)
    for zi in z:
        assert math.isclose(float(zi), -1.0, abs_tol=1e-9)


def test_half_input_matches_cosine():
    """x_i = 0.5 -> RY(pi/2)|0> -> <Z> = cos(pi/2) = 0."""
    x = np.full(N_WIRES, 0.5)
    z = _per_wire_z_expvals(x)
    for zi in z:
        assert math.isclose(float(zi), math.cos(math.pi / 2), abs_tol=1e-9)


def test_mixed_inputs_match_cos_pi_x():
    """For RY(pi*x), <Z> = cos(pi*x). Verify on a varied vector."""
    x = np.array([-1.0, -0.25, 0.25, 1.0])
    z = _per_wire_z_expvals(x)
    for zi, xi in zip(z, x):
        assert math.isclose(float(zi), math.cos(math.pi * xi), abs_tol=1e-9)


def test_rejects_out_of_range_input():
    """Values clearly outside [-1, 1] must raise ValueError."""
    x = np.array([0.0, 0.0, 2.0, 0.0])
    with pytest.raises(ValueError):
        _per_wire_z_expvals(x)


def test_accepts_tiny_tolerance_overshoot():
    """Values overshooting by < 1e-6 should be accepted (no exception)."""
    x = np.array([0.0, 1.0 + 1e-9, -1.0 - 1e-9, 0.5])
    # Should not raise.
    _per_wire_z_expvals(x)


def test_length_mismatch_raises():
    dev = qml.device("default.qubit", wires=N_WIRES)

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circuit(inp):
        angle_encode(inp, wires=list(range(N_WIRES)))
        return qml.expval(qml.PauliZ(0))

    with pytest.raises(ValueError):
        circuit(np.zeros(N_WIRES - 1))
