"""Centralized training loop + run comparison utilities.

Conforms to the shared CSV log schema used by the federated runs:
    round_idx, n_aggregated, n_skipped, mean_local_loss,
    accuracy, f1, auroc, aupr, false_alarm_rate

For centralized runs we map: round_idx=epoch, n_aggregated=1, n_skipped=0,
mean_local_loss=epoch's mean training loss.
"""
from __future__ import annotations

import csv
import math
import os
from typing import Any

import numpy as np
import torch
from torch import nn

from src.evaluation.metrics import binary_metrics

LOG_COLUMNS = [
    "round_idx",
    "n_aggregated",
    "n_skipped",
    "mean_local_loss",
    "accuracy",
    "f1",
    "auroc",
    "aupr",
    "false_alarm_rate",
]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _to_f64_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(arr)).to(torch.float64)


@torch.no_grad()
def _predict_proba(
    model: nn.Module,
    X: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    xs = _to_f64_tensor(X)
    out_chunks = []
    bs = max(1, min(int(batch_size), 32))
    for i in range(0, xs.shape[0], bs):
        chunk = xs[i : i + bs]
        p = model(chunk)
        if p.dim() > 1:
            p = p.squeeze(-1)
        out_chunks.append(p.detach().cpu().numpy())
    return np.concatenate(out_chunks, axis=0).astype(np.float64)


def run_centralized(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int,
    log_csv_path: str,
    verbose: bool = False,
) -> tuple[nn.Module, list[dict[str, Any]]]:
    """Train ``model`` with BCE + Adam on CPU; log per-epoch test metrics."""
    if batch_size > 32:
        batch_size = 32
    batch_size = max(1, int(batch_size))

    os.makedirs(os.path.dirname(os.path.abspath(log_csv_path)), exist_ok=True)

    model = model.to(torch.float64)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCELoss()

    X_train_t = _to_f64_tensor(X_train)
    y_train_t = _to_f64_tensor(y_train)
    n_train = X_train_t.shape[0]

    history: list[dict[str, Any]] = []

    with open(log_csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_COLUMNS)
        writer.writeheader()

        for epoch in range(1, int(epochs) + 1):
            model.train()
            perm = torch.randperm(n_train)
            losses: list[float] = []
            aborted = False

            for i in range(0, n_train, batch_size):
                idx = perm[i : i + batch_size]
                xb = X_train_t[idx]
                yb = y_train_t[idx]

                optimizer.zero_grad()
                pb = model(xb)
                if pb.dim() > 1:
                    pb = pb.squeeze(-1)
                # Clamp away from {0, 1} for numerical safety in BCE.
                pb_safe = pb.clamp(1e-7, 1.0 - 1e-7)
                loss = bce(pb_safe, yb)

                lv = float(loss.detach().item())
                if not math.isfinite(lv):
                    if verbose:
                        print(
                            f"[run_centralized] Non-finite loss at epoch {epoch} batch {i}; aborting."
                        )
                    aborted = True
                    break

                loss.backward()
                optimizer.step()
                losses.append(lv)

            if aborted or not losses:
                break

            mean_loss = float(np.mean(losses))
            y_prob = _predict_proba(model, X_test, batch_size=batch_size)
            metrics = binary_metrics(np.asarray(y_test), y_prob)

            row = {
                "round_idx": epoch,
                "n_aggregated": 1,
                "n_skipped": 0,
                "mean_local_loss": mean_loss,
                "accuracy": metrics["accuracy"],
                "f1": metrics["f1"],
                "auroc": metrics["auroc"],
                "aupr": metrics["aupr"],
                "false_alarm_rate": metrics["false_alarm_rate"],
            }
            writer.writerow(row)
            fh.flush()
            history.append(row)

            if verbose:
                print(
                    f"epoch {epoch}/{epochs}  loss={mean_loss:.4f}  "
                    f"acc={metrics['accuracy']:.4f}  f1={metrics['f1']:.4f}  "
                    f"auroc={metrics['auroc']:.4f}  aupr={metrics['aupr']:.4f}  "
                    f"far={metrics['false_alarm_rate']:.4f}"
                )

    return model, history


def compare_runs(log_csvs: list[str]) -> str:
    """Read each CSV, pull last row, return printable comparison table."""
    headers = ["run", "accuracy", "f1", "auroc", "aupr", "false_alarm_rate"]
    rows: list[list[str]] = []

    for path in log_csvs:
        run_name = os.path.splitext(os.path.basename(path))[0]
        if not os.path.exists(path):
            rows.append([run_name, "MISSING", "-", "-", "-", "-"])
            continue
        last: dict[str, str] | None = None
        with open(path, "r", newline="") as fh:
            reader = csv.DictReader(fh)
            for r in reader:
                last = r
        if last is None:
            rows.append([run_name, "EMPTY", "-", "-", "-", "-"])
            continue

        def _fmt(key: str) -> str:
            v = last.get(key, "")
            try:
                return f"{float(v):.4f}"
            except (TypeError, ValueError):
                return str(v)

        rows.append(
            [
                run_name,
                _fmt("accuracy"),
                _fmt("f1"),
                _fmt("auroc"),
                _fmt("aupr"),
                _fmt("false_alarm_rate"),
            ]
        )

    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    sep = "  "

    def _line(cells: list[str]) -> str:
        return sep.join(c.ljust(widths[i]) for i, c in enumerate(cells))

    lines = [_line(headers), _line(["-" * w for w in widths])]
    lines.extend(_line(r) for r in rows)
    return "\n".join(lines)
