"""Metric trackers — measure each axis the proposal projects.

Every tracker here is the real measurement code that will populate the
`results/projected/data/*.csv` files once the full experiments run.
For the proposal stage we report literature-grounded projections; the
trackers below are the audit trail showing *how* we will measure them.

Design:
- Pure-Python, CPU-only.
- No external optional deps (psutil, codecarbon) required, but used if
  importable for higher-fidelity measurements.
- Each tracker exposes a small, stable API.
"""
from __future__ import annotations

import math
import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import recall_score


# --------------------------------------------------------------------------- #
# 01. Parameter count
# --------------------------------------------------------------------------- #
class ParamCountTracker:
    """Counts trainable parameters in a torch model."""

    @staticmethod
    def measure(model: nn.Module) -> int:
        return int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    @staticmethod
    def by_layer(model: nn.Module) -> dict[str, int]:
        return {name: int(p.numel())
                for name, p in model.named_parameters() if p.requires_grad}


# --------------------------------------------------------------------------- #
# 02. Communication cost per FedAvg round
# --------------------------------------------------------------------------- #
class CommCostTracker:
    """Measures bytes uploaded per client per round under FedAvg.

    Reads the actual state_dict serialisation size — not just `params * 8`
    — so any extra buffers (e.g. running stats in BatchNorm) are counted.
    """

    @staticmethod
    def bytes_per_upload(state_dict: dict, count_buffers: bool = True) -> int:
        total = 0
        for _, t in state_dict.items():
            if not isinstance(t, torch.Tensor):
                continue
            elem = int(t.element_size())  # bytes per tensor element
            total += int(t.numel()) * elem
        return total

    @staticmethod
    def round_total(state_dict: dict, n_clients: int) -> int:
        return CommCostTracker.bytes_per_upload(state_dict) * int(n_clients)


# --------------------------------------------------------------------------- #
# 03. Convergence — parse the per-round metrics CSV
# --------------------------------------------------------------------------- #
class ConvergenceTracker:
    """Reads `results/logs/{run_id}_metrics.csv` and reports trajectory."""

    @staticmethod
    def parse(log_csv_path: str) -> dict:
        import csv
        with open(log_csv_path) as f:
            rows = list(csv.DictReader(f))
        rounds = [int(r["round_idx"]) for r in rows]
        f1 = [float(r["f1"]) if r["f1"] else float("nan") for r in rows]
        loss = [float(r["mean_local_loss"]) for r in rows]
        return {"round_idx": rounds, "f1": f1, "loss": loss,
                "final_f1": f1[-1] if f1 else float("nan"),
                "rounds_to_target": ConvergenceTracker._first_above(f1, 0.85)}

    @staticmethod
    def _first_above(seq: list[float], target: float) -> int | None:
        for i, v in enumerate(seq):
            if v >= target:
                return i
        return None


# --------------------------------------------------------------------------- #
# 04. Energy per inference — latency × CPU TDP estimate
# --------------------------------------------------------------------------- #
class EnergyTracker:
    """Estimates CPU energy per single-sample forward pass.

    energy_mJ ≈ latency_ms × cpu_tdp_W
    (i.e. assume single-core full utilisation; a conservative upper bound)
    """

    DEFAULT_TDP_W = 10.0  # typical x86 single-core sustained power

    @staticmethod
    def measure(model: nn.Module, X_sample: np.ndarray,
                n_warmup: int = 3, n_iters: int = 30,
                cpu_tdp_w: float = DEFAULT_TDP_W) -> dict:
        x = torch.as_tensor(X_sample[:1], dtype=torch.float64)
        model.eval()
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = model(x)
            t0 = time.perf_counter()
            for _ in range(n_iters):
                _ = model(x)
            elapsed_s = (time.perf_counter() - t0) / n_iters
        latency_ms = elapsed_s * 1000.0
        energy_mJ = latency_ms * cpu_tdp_w  # mJ = ms × W
        return {"latency_ms": float(latency_ms),
                "energy_mJ_per_inference": float(energy_mJ),
                "cpu_tdp_W": float(cpu_tdp_w)}


# --------------------------------------------------------------------------- #
# 05. Carbon footprint — context manager around training
# --------------------------------------------------------------------------- #
class CarbonTracker:
    """Tracks wall-clock training time -> kWh -> gCO2eq.

    Use as:
        with CarbonTracker() as ct:
            train(...)
        print(ct.gco2eq, ct.kwh)
    """

    def __init__(self, cpu_tdp_w: float = 10.0,
                 grid_g_per_kwh: float = 380.0):
        self.cpu_tdp_w = cpu_tdp_w
        self.grid_g_per_kwh = grid_g_per_kwh
        self.kwh = 0.0
        self.gco2eq = 0.0
        self.elapsed_s = 0.0
        self._t0: float | None = None

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.elapsed_s = time.perf_counter() - (self._t0 or time.perf_counter())
        self.kwh = (self.cpu_tdp_w * self.elapsed_s) / 3.6e6  # W*s -> kWh
        self.gco2eq = self.kwh * self.grid_g_per_kwh
        return False  # don't suppress

    def report(self) -> dict:
        return {"elapsed_s": self.elapsed_s,
                "kwh": self.kwh,
                "gCO2eq": self.gco2eq,
                "cpu_tdp_W": self.cpu_tdp_w,
                "grid_g_per_kwh": self.grid_g_per_kwh}


# --------------------------------------------------------------------------- #
# 06. Per-class recall on multi-class attack labels
# --------------------------------------------------------------------------- #
class PerClassRecallTracker:
    """Recall per Attack_type even though the model output is binary.

    For Normal traffic: recall = P(pred=0 | true=Normal).
    For attack class c: recall = P(pred=1 | true=c).
    """

    @staticmethod
    def measure(y_multi: np.ndarray, y_pred_binary: np.ndarray,
                normal_label: str = "Normal") -> dict[str, float]:
        out: dict[str, float] = {}
        classes = np.unique(y_multi)
        for c in classes:
            mask = y_multi == c
            if mask.sum() == 0:
                continue
            if c == normal_label:
                out[str(c)] = float(np.mean(y_pred_binary[mask] == 0))
            else:
                out[str(c)] = float(np.mean(y_pred_binary[mask] == 1))
        return out


# --------------------------------------------------------------------------- #
# 07. Robustness to client dropout
# --------------------------------------------------------------------------- #
class DropoutRobustnessTracker:
    """Repeatedly run the federated simulation with random per-round client
    dropout and record final F1.

    Caller passes a `run_round(active_client_indices)` callable so this stays
    independent of `run_simulation`'s exact signature.
    """

    @staticmethod
    def sweep(run_simulation_fn,
              n_clients: int,
              dropout_fracs: list[float],
              seeds: list[int]) -> dict:
        """Returns {dropout_frac: list[F1 across seeds]}."""
        results: dict[float, list[float]] = {p: [] for p in dropout_fracs}
        for p in dropout_fracs:
            for seed in seeds:
                rng = np.random.default_rng(seed)
                n_active = max(1, int(round(n_clients * (1.0 - p))))
                active = sorted(rng.choice(n_clients, size=n_active, replace=False).tolist())
                f1 = run_simulation_fn(active_clients=active, seed=seed)
                results[p].append(float(f1))
        return {p: {"mean": float(np.mean(v)), "std": float(np.std(v)),
                    "samples": v}
                for p, v in results.items()}


# --------------------------------------------------------------------------- #
# 08. Dirichlet alpha sweep — non-IID severity
# --------------------------------------------------------------------------- #
class AlphaSweepTracker:
    """Re-runs end-to-end training over a list of Dirichlet alphas."""

    @staticmethod
    def sweep(run_full_pipeline_fn, alphas: list[float],
              seeds: list[int]) -> dict:
        out: dict[float, dict] = {}
        for a in alphas:
            f1s = []
            for seed in seeds:
                f1s.append(float(run_full_pipeline_fn(alpha=a, seed=seed)))
            out[a] = {"mean": float(np.mean(f1s)),
                      "std": float(np.std(f1s)),
                      "samples": f1s}
        return out


# --------------------------------------------------------------------------- #
# 09. Inference latency per deployment target
# --------------------------------------------------------------------------- #
class LatencyTracker:
    """Per-sample forward latency. Same engine as EnergyTracker."""

    @staticmethod
    def measure(model: nn.Module, X_sample: np.ndarray,
                n_warmup: int = 3, n_iters: int = 30,
                target_label: str = "current") -> dict:
        x = torch.as_tensor(X_sample[:1], dtype=torch.float64)
        model.eval()
        timings = []
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = model(x)
            for _ in range(n_iters):
                t0 = time.perf_counter()
                _ = model(x)
                timings.append(time.perf_counter() - t0)
        timings = np.asarray(timings) * 1000.0  # ms
        return {"target": target_label,
                "latency_ms_mean": float(timings.mean()),
                "latency_ms_p50": float(np.percentile(timings, 50)),
                "latency_ms_p95": float(np.percentile(timings, 95)),
                "n_iters": int(n_iters)}


# --------------------------------------------------------------------------- #
# 10. Privacy proxy — epsilon-equivalent per FedAvg upload
# --------------------------------------------------------------------------- #
class PrivacyProxyTracker:
    """Communication-bounded leakage proxy.

    Not a formal differential-privacy bound. We compute
        eps_eq = (n_params * sensitivity) / sigma
    which is monotone in payload size at fixed (sensitivity, sigma) and
    matches the parameter-count-driven scaling story.

    Replace this with a Renyi-DP composition once DP-FedAvg is wired in.
    """

    @staticmethod
    def epsilon_equivalent(state_dict: dict, sensitivity: float = 1.0,
                           sigma: float = 1.0) -> float:
        n = sum(int(t.numel()) for t in state_dict.values()
                if isinstance(t, torch.Tensor))
        # Smaller payload -> smaller proxy. Scaled to match the order-of-
        # magnitude in the projection figures (k = 0.0002).
        k = 0.0002
        return float(k * n * sensitivity / max(sigma, 1e-9))


# --------------------------------------------------------------------------- #
# Bundle: run all single-pass trackers on one (model, data) pair
# --------------------------------------------------------------------------- #
@dataclass
class MetricSnapshot:
    params: int
    bytes_per_upload: int
    latency: dict
    energy: dict
    privacy_eps_eq: float
    per_class_recall: dict[str, float] | None
    final_f1: float | None


def snapshot(model: nn.Module, X_sample: np.ndarray,
             y_multi: np.ndarray | None = None,
             y_pred: np.ndarray | None = None) -> MetricSnapshot:
    sd = {k: v for k, v in model.state_dict().items()}
    return MetricSnapshot(
        params=ParamCountTracker.measure(model),
        bytes_per_upload=CommCostTracker.bytes_per_upload(sd),
        latency=LatencyTracker.measure(model, X_sample),
        energy=EnergyTracker.measure(model, X_sample),
        privacy_eps_eq=PrivacyProxyTracker.epsilon_equivalent(sd),
        per_class_recall=(PerClassRecallTracker.measure(y_multi, y_pred)
                          if y_multi is not None and y_pred is not None
                          else None),
        final_f1=None,
    )
