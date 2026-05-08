"""Central FedAvg aggregator.

Takes a list of LocalUpdate objects, drops NaN updates (gotcha #3), and
returns an averaged state_dict. Supports sample-weighted averaging.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
import torch.nn as nn

from src.evaluation.metrics import binary_metrics
from src.federated.client import LocalUpdate


def fedavg(
    updates: list[LocalUpdate],
    weighted: bool = True,
) -> tuple[dict, list[int]]:
    """Average state_dicts. Returns (averaged_state_dict, skipped_client_ids).

    Parameters
    ----------
    updates : list[LocalUpdate]
    weighted : bool
        If True, weight by ``n_samples``; otherwise simple mean.
    """
    valid = [u for u in updates if u.state_dict is not None]
    skipped = [u.client_id for u in updates if u.state_dict is None]
    if not valid:
        raise RuntimeError("FedAvg: all clients diverged (no valid updates).")

    if weighted:
        total = float(sum(u.n_samples for u in valid))
        if total <= 0:
            raise RuntimeError("FedAvg: total sample count is zero.")
        weights = [u.n_samples / total for u in valid]
    else:
        weights = [1.0 / len(valid)] * len(valid)

    keys = valid[0].state_dict.keys()
    averaged: dict = {}
    for k in keys:
        stacked = torch.stack(
            [u.state_dict[k].detach().to(torch.float64) for u in valid], dim=0
        )
        w = torch.tensor(weights, dtype=torch.float64).view(-1, *([1] * (stacked.dim() - 1)))
        averaged[k] = (stacked * w).sum(dim=0)
        # Final safety: NaN check on the aggregated tensor.
        if torch.isnan(averaged[k]).any() or torch.isinf(averaged[k]).any():
            raise RuntimeError(f"FedAvg produced NaN/Inf for key '{k}'.")
    return averaged, skipped


class FederatedServer:
    """Holds the global model and orchestrates FedAvg across rounds."""

    def __init__(self, model_factory: Callable[[], nn.Module]) -> None:
        self.model_factory = model_factory
        self.global_model: nn.Module = model_factory().to(torch.float64)

    def get_global_params(self) -> dict:
        return {k: v.detach().clone() for k, v in self.global_model.state_dict().items()}

    def aggregate(self, updates: list[LocalUpdate], weighted: bool = True) -> list[int]:
        """FedAvg `updates` into the global model. Returns skipped client IDs."""
        averaged, skipped = fedavg(updates, weighted=weighted)
        self.global_model.load_state_dict(averaged)
        return skipped

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
        self.global_model.eval()
        with torch.no_grad():
            X_t = torch.as_tensor(X_test, dtype=torch.float64)
            probs = self.global_model(X_t).cpu().numpy()
        return binary_metrics(np.asarray(y_test), probs)
