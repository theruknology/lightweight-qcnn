"""QCNN ansatz on 8 qubits.

Implements the small-scale QCNN described in CLAUDE.md, mirroring Cong et al.
(2019):

    Encoding (RY angle encoding on 8 wires)
    Conv1 on (0,1) (2,3) (4,5) (6,7)
    Pool1 traces out wires {1, 3, 5, 7}      -> active wires {0, 2, 4, 6}
    Conv2 on (0,2) (4,6)
    Pool2 traces out wires {2, 6}            -> active wires {0, 4}
    FC unitary on (0, 4)
    Measurement: <Z_0>

Parameter budget
----------------
``conv_block`` uses 4 params: RY on each wire, CNOT entangler, then RY on
each wire again. A simple, gradient-friendly two-qubit block.

``pool_block`` uses 1 param: a measurement-conditioned RY on the sink wire,
implemented as CRY(theta, source -> sink) followed by tracing out ``source``
in the QCNN's deterministic-circuit form (we leave ``source`` idle for the
remainder of the circuit, which is equivalent to a partial trace because no
later gate touches it).

Counts:
    Conv1:  4 blocks * 4 params = 16
    Pool1:  4 blocks * 1 param  =  4
    Conv2:  2 blocks * 4 params =  8
    Pool2:  2 blocks * 1 param  =  2
    FC   :  1 block  * 4 params =  4
    -------------------------------
    Total trainable parameters  = 34

This sits within the spec's [12, 60] window and is in the same order of
magnitude as the ~24 target while keeping the ansatz expressive enough for
binary anomaly detection.
"""

from __future__ import annotations

from typing import Sequence

import pennylane as qml

from src.quantum.encoding import angle_encode


N_QUBITS: int = 8


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def conv_block(params, wires: Sequence[int]) -> None:
    """Parameterized 2-qubit convolutional unitary.

    Layout: RY(p0) on w0, RY(p1) on w1, CNOT(w0->w1), RY(p2) on w0, RY(p3)
    on w1.

    Parameters
    ----------
    params : array-like, shape (4,)
    wires  : pair of wire indices
    """
    w0, w1 = wires[0], wires[1]
    qml.RY(params[0], wires=w0)
    qml.RY(params[1], wires=w1)
    qml.CNOT(wires=[w0, w1])
    qml.RY(params[2], wires=w0)
    qml.RY(params[3], wires=w1)


def pool_block(params, source_wire: int, sink_wire: int) -> None:
    """Pooling unitary that effectively traces out ``source_wire``.

    We apply CRY(params[0], source -> sink). The source wire is then left
    untouched by every subsequent gate in :func:`qcnn_circuit`, which is
    operationally equivalent to a partial trace for the purposes of the
    final ``<Z_0>`` expectation (the marginal on the kept wires is the same
    as if we had measured and discarded the source).

    Parameters
    ----------
    params : array-like, shape (1,)
    """
    qml.CRY(params[0], wires=[source_wire, sink_wire])


# ---------------------------------------------------------------------------
# Full ansatz
# ---------------------------------------------------------------------------


# Names match the kwargs that the QNode receives from ``qml.qnn.TorchLayer``.
WEIGHT_SHAPES: dict = {
    "conv1": (4, 4),  # 4 conv blocks, 4 params each
    "pool1": (4, 1),  # 4 pool blocks, 1 param each
    "conv2": (2, 4),  # 2 conv blocks
    "pool2": (2, 1),  # 2 pool blocks
    "fc":    (1, 4),  # 1 final conv-style block on (0, 4)
}


N_PARAMS: int = sum(int(s[0]) * int(s[1]) for s in WEIGHT_SHAPES.values())
assert N_PARAMS == 34, f"Unexpected parameter count {N_PARAMS}"


def qcnn_circuit(inputs, conv1, pool1, conv2, pool2, fc):
    """Full QCNN circuit. Returns ``<Z_0>`` in [-1, 1]."""

    # --- Encoding ---------------------------------------------------------
    angle_encode(inputs, wires=list(range(N_QUBITS)))

    # --- Conv1 on (0,1) (2,3) (4,5) (6,7) --------------------------------
    conv_pairs_1 = [(0, 1), (2, 3), (4, 5), (6, 7)]
    for i, pair in enumerate(conv_pairs_1):
        conv_block(conv1[i], pair)

    # --- Pool1: trace out {1, 3, 5, 7} -----------------------------------
    pool_pairs_1 = [(1, 0), (3, 2), (5, 4), (7, 6)]  # (source, sink)
    for i, (src, snk) in enumerate(pool_pairs_1):
        pool_block(pool1[i], src, snk)

    # Active wires now: {0, 2, 4, 6}

    # --- Conv2 on (0,2) (4,6) --------------------------------------------
    conv_pairs_2 = [(0, 2), (4, 6)]
    for i, pair in enumerate(conv_pairs_2):
        conv_block(conv2[i], pair)

    # --- Pool2: trace out {2, 6} -----------------------------------------
    pool_pairs_2 = [(2, 0), (6, 4)]
    for i, (src, snk) in enumerate(pool_pairs_2):
        pool_block(pool2[i], src, snk)

    # Active wires now: {0, 4}

    # --- FC unitary on (0, 4) --------------------------------------------
    conv_block(fc[0], (0, 4))

    # --- Measurement -----------------------------------------------------
    return qml.expval(qml.PauliZ(0))
