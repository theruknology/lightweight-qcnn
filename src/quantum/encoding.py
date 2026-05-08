"""Angle encoding for the QCNN.

Maps a classical feature vector x in [-1, 1]^n_wires to a product state
|psi> = prod_i RY(pi * x_i) |0> via single-qubit RY rotations. One gate
per feature, depth O(1), trainable-parameter-free.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import pennylane as qml


# Tolerance applied when checking that inputs lie inside [-1, 1]. PCA outputs
# can drift very slightly outside the unit interval due to floating point
# error; we clip within tolerance and reject anything beyond that.
_RANGE_TOL = 1e-6


def _as_numeric_array(x):
    """Convert x to a numpy array of floats for range/shape checks.

    Works for torch tensors, numpy arrays, lists, and pennylane numpy arrays.
    Returns ``None`` if ``x`` cannot be converted to a numeric array (e.g.
    abstract tracer objects used during QNode construction).
    """
    import numpy as _np

    try:
        if hasattr(x, "detach"):  # torch.Tensor
            arr = x.detach().cpu().numpy()
        else:
            arr = _np.asarray(x)
        return arr.astype(float, copy=False)
    except Exception:
        return None


def angle_encode(x, wires: Sequence[int]) -> None:
    """Apply RY(pi * x_i) to each wire.

    Parameters
    ----------
    x : array-like of shape (n_wires,)
        Feature vector. Each component must lie in [-1, 1] (a small numerical
        tolerance is allowed and clipped). Values exceeding the tolerance
        raise ``ValueError`` so we never silently corrupt training inputs.
    wires : sequence of int
        Qubit indices to encode onto. ``len(wires)`` must equal ``len(x)``.

    Notes
    -----
    No trainable parameters. This is a data-loading subroutine and must be
    called inside a QNode.
    """
    wires = list(wires)
    arr = _as_numeric_array(x)

    if arr is not None:
        # The feature axis is always the last axis. For an unbatched input,
        # arr.shape == (n_wires,). For a broadcasted batch (PennyLane
        # parameter broadcasting), arr.shape == (batch, n_wires) and
        # ``qml.RY`` accepts a vector of angles natively.
        feat_dim = arr.shape[-1] if arr.ndim >= 1 else 0
        if feat_dim != len(wires):
            raise ValueError(
                f"angle_encode: expected last dim of x to be {len(wires)} "
                f"(= len(wires)), got shape {tuple(arr.shape)}"
            )

        # Range check: any value outside [-1, 1] beyond tolerance is fatal.
        amin = float(arr.min()) if arr.size else 0.0
        amax = float(arr.max()) if arr.size else 0.0
        if amin < -1.0 - _RANGE_TOL or amax > 1.0 + _RANGE_TOL:
            raise ValueError(
                f"angle_encode: input outside [-1, 1] "
                f"(min={amin}, max={amax}, tolerance={_RANGE_TOL})."
            )

    pi = math.pi
    # Index tensors directly so torch autograd sees x[..., i] as the leaf
    # for the rotation angle. Indexing with ``...`` keeps any leading batch
    # dimension intact and gives qml.RY a vector of angles.
    for i, w in enumerate(wires):
        try:
            angle = pi * x[..., i]
        except (TypeError, IndexError):
            angle = pi * x[i]
        qml.RY(angle, wires=w)
