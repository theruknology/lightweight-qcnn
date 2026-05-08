"""Federated training wrapper for classical baselines (FedAvg).

Sequential simulation only — per CLAUDE.md, no multiprocessing. Skips clients
whose local loss became NaN (gotcha #3).
"""
from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.metrics import binary_metrics


def fedavg_state_dicts(state_dicts: list[dict]) -> dict:
    """Element-wise mean of a list of compatible state_dicts."""
    if not state_dicts:
        raise ValueError("Cannot FedAvg an empty list of state_dicts.")
    keys = state_dicts[0].keys()
    averaged = {}
    for k in keys:
        stacked = torch.stack([sd[k].detach().to(torch.float64) for sd in state_dicts], dim=0)
        averaged[k] = stacked.mean(dim=0)
    return averaged


class ClassicalFedTrainer:
    """Synchronous FedAvg over classical models on local shards."""

    def __init__(
        self,
        model_factory: Callable[[], nn.Module],
        shards: list[dict],
        lr: float = 1e-2,
        local_epochs: int = 1,
        batch_size: int = 32,
    ) -> None:
        if not shards:
            raise ValueError("`shards` must be a non-empty list.")
        self.model_factory = model_factory
        self.shards = shards
        self.lr = lr
        self.local_epochs = local_epochs
        self.batch_size = min(batch_size, 32)  # CLAUDE.md cap
        self.global_model: nn.Module = model_factory()
        self.global_model.to(torch.float64)
        self.loss_fn = nn.BCELoss()

    # ------------------------------------------------------------------ #
    def _make_loader(self, X: np.ndarray, y: np.ndarray) -> DataLoader:
        X_t = torch.as_tensor(X, dtype=torch.float64)
        y_t = torch.as_tensor(y, dtype=torch.float64)
        ds = TensorDataset(X_t, y_t)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=True)

    def _train_local(self, shard: dict) -> tuple[dict | None, float]:
        """Train a fresh local copy starting from the global state. Returns (state_dict|None, loss)."""
        local_model = self.model_factory()
        local_model.to(torch.float64)
        local_model.load_state_dict(deepcopy(self.global_model.state_dict()))
        opt = torch.optim.Adam(local_model.parameters(), lr=self.lr)
        loader = self._make_loader(shard["X_train"], shard["y_train"])

        last_loss = float("nan")
        local_model.train()
        for _ in range(self.local_epochs):
            for xb, yb in loader:
                opt.zero_grad()
                prob = local_model(xb).clamp(1e-7, 1 - 1e-7)
                loss = self.loss_fn(prob, yb)
                if torch.isnan(loss) or torch.isinf(loss):
                    return None, float("nan")
                loss.backward()
                opt.step()
                last_loss = float(loss.detach().item())

        # Final NaN check on parameters.
        for p in local_model.parameters():
            if torch.isnan(p).any() or torch.isinf(p).any():
                return None, float("nan")
        return local_model.state_dict(), last_loss

    # ------------------------------------------------------------------ #
    def train_round(self) -> dict[str, float]:
        """Run one federated round: local train -> FedAvg -> broadcast."""
        client_states: list[dict] = []
        client_losses: list[float] = []
        skipped: list[int] = []

        for shard in self.shards:
            sd, loss = self._train_local(shard)
            if sd is None:
                skipped.append(int(shard["client_id"]))
                continue
            client_states.append(sd)
            client_losses.append(loss)

        if not client_states:
            raise RuntimeError("All clients diverged (NaN). Cannot aggregate.")

        averaged = fedavg_state_dicts(client_states)
        self.global_model.load_state_dict(averaged)

        return {
            "n_clients_aggregated": float(len(client_states)),
            "n_clients_skipped": float(len(skipped)),
            "mean_local_loss": float(np.mean(client_losses)),
        }

    # ------------------------------------------------------------------ #
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
        self.global_model.eval()
        with torch.no_grad():
            X_t = torch.as_tensor(X_test, dtype=torch.float64)
            probs = self.global_model(X_t).cpu().numpy()
        return binary_metrics(np.asarray(y_test), probs)
