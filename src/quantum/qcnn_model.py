"""PyTorch ``nn.Module`` wrapper around the QCNN circuit.

Exposes a single class :class:`QCNNModel` whose forward maps a
``(batch, 8)`` float64 tensor of PCA features to a ``(batch,)`` tensor of
probabilities in ``[0, 1]``.

The probability is obtained from the PauliZ expectation value
``z in [-1, 1]`` via the affine map ``p = (z + 1) / 2``. We chose this over
``sigmoid(alpha * z)`` because it is monotone, parameter-free, and
preserves the QNode's full dynamic range for downstream BCE loss.
"""

from __future__ import annotations

import pennylane as qml
import torch
from torch import nn

from src.quantum.qcnn_circuit import (
    N_QUBITS,
    WEIGHT_SHAPES,
    qcnn_circuit,
)


class QCNNModel(nn.Module):
    """QCNN binary classifier.

    Parameters
    ----------
    n_qubits : int, optional
        Defaults to :data:`src.quantum.qcnn_circuit.N_QUBITS` (=8). Provided
        only for testing flexibility; production usage should leave the
        default since the ansatz is hard-coded for 8 wires.
    """

    def __init__(self, n_qubits: int = N_QUBITS) -> None:
        super().__init__()
        if n_qubits != N_QUBITS:
            raise ValueError(
                f"QCNNModel: ansatz is fixed to {N_QUBITS} qubits, got {n_qubits}"
            )

        # CPU-only statevector simulator. ``diff_method='backprop'`` is the
        # default for default.qubit and gives exact gradients without shots.
        dev = qml.device("default.qubit", wires=n_qubits)

        qnode = qml.QNode(
            qcnn_circuit,
            dev,
            interface="torch",
            diff_method="backprop",
        )

        # ``TorchLayer`` registers each entry of WEIGHT_SHAPES as a learnable
        # ``nn.Parameter`` and dispatches per-sample forward passes for us.
        self.q_layer = qml.qnn.TorchLayer(qnode, WEIGHT_SHAPES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(batch, 8)``, dtype float64, values in ``[-1, 1]``.

        Returns
        -------
        torch.Tensor
            Shape ``(batch,)``, dtype float64, values in ``[0, 1]``.
        """
        if x.dim() != 2 or x.shape[-1] != N_QUBITS:
            raise ValueError(
                f"QCNNModel.forward: expected (batch, {N_QUBITS}), got {tuple(x.shape)}"
            )

        # TorchLayer returns shape (batch,) or (batch, 1) depending on the
        # PennyLane version; squeeze defensively to (batch,).
        z = self.q_layer(x)
        if z.dim() > 1:
            z = z.squeeze(-1)

        # Affine [-1, 1] -> [0, 1] mapping. Numerically stable, monotone,
        # parameter-free.
        p = (z + 1.0) / 2.0
        return p
