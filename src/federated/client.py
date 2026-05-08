"""Federated client: local trainer holding one shard.

Generic over any ``nn.Module`` returning ``(batch,)`` probabilities. Used by
both the QCNN federated simulation and classical federated baselines.
"""
from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

MAX_BATCH_SIZE = 32  # CLAUDE.md hard cap for quantum forward passes


@dataclass
class LocalUpdate:
    client_id: int
    state_dict: dict | None  # None => diverged (NaN), skip in aggregation
    n_samples: int
    last_loss: float


class FederatedClient:
    """Holds a local model copy and trains on one shard.

    Parameters
    ----------
    client_id : int
    shard : dict
        One element from `partitioner.get_federated_shards(...).shards`.
    model_factory : Callable[[], nn.Module]
        Returns a freshly-initialised model. Called once at construction; the
        global params are loaded each round before local training.
    lr, local_epochs, batch_size : training hyperparams.
    """

    def __init__(
        self,
        client_id: int,
        shard: dict,
        model_factory: Callable[[], nn.Module],
        lr: float = 1e-2,
        local_epochs: int = 1,
        batch_size: int = 16,
    ) -> None:
        if shard.get("X_train") is None or shard.get("y_train") is None:
            raise ValueError("shard missing X_train/y_train")
        self.client_id = client_id
        self.shard = shard
        self.model_factory = model_factory
        self.lr = lr
        self.local_epochs = local_epochs
        self.batch_size = min(batch_size, MAX_BATCH_SIZE)
        self.model: nn.Module = model_factory().to(torch.float64)
        self.loss_fn = nn.BCELoss()

    # ------------------------------------------------------------------ #
    def get_params(self) -> dict:
        return deepcopy(self.model.state_dict())

    def set_params(self, state_dict: dict) -> None:
        self.model.load_state_dict(deepcopy(state_dict))

    # ------------------------------------------------------------------ #
    def _make_loader(self) -> DataLoader:
        X = torch.as_tensor(self.shard["X_train"], dtype=torch.float64)
        y = torch.as_tensor(self.shard["y_train"], dtype=torch.float64)
        return DataLoader(
            TensorDataset(X, y),
            batch_size=self.batch_size,
            shuffle=True,
        )

    def train_one_round(self) -> LocalUpdate:
        """Local SGD for `local_epochs`. Returns LocalUpdate.

        If a NaN/Inf loss or parameter is encountered, returns
        ``state_dict=None`` so the server can skip this client.
        """
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loader = self._make_loader()
        last_loss = float("nan")
        self.model.train()
        for _ in range(self.local_epochs):
            for xb, yb in loader:
                opt.zero_grad()
                raw = self.model(xb)
                if torch.isnan(raw).any() or torch.isinf(raw).any():
                    return LocalUpdate(self.client_id, None, len(xb), float("nan"))
                prob = raw.clamp(1e-7, 1 - 1e-7)
                loss = self.loss_fn(prob, yb)
                if torch.isnan(loss) or torch.isinf(loss):
                    return LocalUpdate(self.client_id, None, len(xb), float("nan"))
                loss.backward()
                opt.step()
                last_loss = float(loss.detach().item())

        for p in self.model.parameters():
            if torch.isnan(p).any() or torch.isinf(p).any():
                return LocalUpdate(self.client_id, None, len(self.shard["y_train"]),
                                   float("nan"))

        return LocalUpdate(
            client_id=self.client_id,
            state_dict=self.get_params(),
            n_samples=int(len(self.shard["y_train"])),
            last_loss=float(last_loss),
        )

    # ------------------------------------------------------------------ #
    def evaluate_local(self) -> dict[str, float]:
        """Eval on this client's val split. Returns dict with 'val_loss', 'val_acc'."""
        X = torch.as_tensor(self.shard["X_val"], dtype=torch.float64)
        y = torch.as_tensor(self.shard["y_val"], dtype=torch.float64)
        self.model.eval()
        with torch.no_grad():
            prob = self.model(X).clamp(1e-7, 1 - 1e-7)
            loss = float(self.loss_fn(prob, y).item())
            acc = float(((prob >= 0.5).double() == y).double().mean().item())
        return {"val_loss": loss, "val_acc": acc}
