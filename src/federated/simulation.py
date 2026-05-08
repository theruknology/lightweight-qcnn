"""Federated simulation orchestrator.

Synchronous loop over N rounds. Each round:
  1. Server broadcasts global params to all clients.
  2. Each client trains locally for `local_epochs`.
  3. Server FedAvg-aggregates valid updates and updates global model.
  4. Optionally evaluate global model on the test set and log metrics.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch.nn as nn

from src.federated.client import FederatedClient
from src.federated.server import FederatedServer


@dataclass
class RoundLog:
    round_idx: int
    n_aggregated: int
    n_skipped: int
    mean_local_loss: float
    test_metrics: dict[str, float] = field(default_factory=dict)


def run_simulation(
    shards: list[dict],
    model_factory: Callable[[], nn.Module],
    n_rounds: int = 10,
    lr: float = 1e-2,
    local_epochs: int = 1,
    batch_size: int = 16,
    X_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    weighted_avg: bool = True,
    verbose: bool = False,
) -> tuple[FederatedServer, list[RoundLog]]:
    """Run `n_rounds` of synchronous FedAvg.

    Returns the final server (with trained global model) and per-round logs.
    """
    if n_rounds < 1:
        raise ValueError("n_rounds must be >= 1")

    server = FederatedServer(model_factory)
    clients = [
        FederatedClient(
            client_id=int(s["client_id"]),
            shard=s,
            model_factory=model_factory,
            lr=lr,
            local_epochs=local_epochs,
            batch_size=batch_size,
        )
        for s in shards
    ]

    logs: list[RoundLog] = []
    for r in range(n_rounds):
        global_params = server.get_global_params()
        for c in clients:
            c.set_params(global_params)

        updates = [c.train_one_round() for c in clients]
        skipped = server.aggregate(updates, weighted=weighted_avg)

        valid_losses = [u.last_loss for u in updates if u.state_dict is not None]
        mean_loss = float(np.mean(valid_losses)) if valid_losses else float("nan")

        test_metrics: dict[str, float] = {}
        if X_test is not None and y_test is not None:
            test_metrics = server.evaluate(X_test, y_test)

        log = RoundLog(
            round_idx=r,
            n_aggregated=len(updates) - len(skipped),
            n_skipped=len(skipped),
            mean_local_loss=mean_loss,
            test_metrics=test_metrics,
        )
        logs.append(log)
        if verbose:
            print(f"[round {r}] agg={log.n_aggregated} skip={log.n_skipped} "
                  f"loss={mean_loss:.4f} metrics={test_metrics}")

    return server, logs
