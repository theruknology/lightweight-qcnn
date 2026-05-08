"""Run every metric tracker against the trained models and print a report.

Demonstrates that the trackers in `src/evaluation/trackers.py` are wired
up end-to-end. Loads the saved `.pt` checkpoints from `results/models/`
and the processed real dataset from `data/processed/real_processed.npz`,
then exercises every tracker.

Run:
    venv/bin/python scripts/run_metric_tracking.py
"""
from __future__ import annotations

import csv
import glob
import os
import sys

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

torch.set_default_dtype(torch.float64)

from src.baselines.classical_cnn import ClassicalCNN
from src.evaluation.trackers import (
    CarbonTracker,
    CommCostTracker,
    ConvergenceTracker,
    EnergyTracker,
    LatencyTracker,
    ParamCountTracker,
    PerClassRecallTracker,
    PrivacyProxyTracker,
)
from src.quantum.qcnn_model import QCNNModel

OUT_CSV = os.path.join(PROJECT_ROOT, "results", "projected", "data",
                       "11_tracker_measurements.csv")


def _model_for(run_id: str):
    """Pick the right architecture for a saved run_id."""
    if run_id.startswith("qcnn"):
        return QCNNModel(n_qubits=8)
    if run_id.startswith("classical"):
        return ClassicalCNN(n_features=8)
    raise ValueError(f"unknown run_id prefix: {run_id}")


def _load_data():
    p = os.path.join(PROJECT_ROOT, "data", "processed", "real_processed.npz")
    d = np.load(p, allow_pickle=True)
    return {
        "X_test": d["X_test"].astype(np.float64),
        "y_test": d["y_test"].astype(np.int64),
        "y_multi_test": d["y_multi_test"],
    }


def _latest_runs() -> list[str]:
    pat = os.path.join(PROJECT_ROOT, "results", "models", "*_global_model.pt")
    paths = sorted(glob.glob(pat), key=os.path.getmtime, reverse=True)
    seen = set()
    out = []
    for p in paths:
        run = os.path.basename(p).replace("_global_model.pt", "")
        # one per model family
        family = run.split("_2026")[0]
        if family in seen:
            continue
        seen.add(family)
        out.append(run)
    return out


def main():
    data = _load_data()
    runs = _latest_runs()
    if not runs:
        print("No saved models in results/models/. Run training first.")
        return
    print(f"Tracking metrics for {len(runs)} runs: {runs}")

    rows = []
    for run_id in runs:
        ckpt = os.path.join(PROJECT_ROOT, "results", "models",
                            f"{run_id}_global_model.pt")
        log = os.path.join(PROJECT_ROOT, "results", "logs",
                           f"{run_id}_metrics.csv")
        model = _model_for(run_id)
        model.load_state_dict(torch.load(ckpt, map_location="cpu",
                                         weights_only=True))
        model.eval()

        # 01 params
        params = ParamCountTracker.measure(model)
        # 02 comm cost
        comm = CommCostTracker.bytes_per_upload(model.state_dict())
        # 03 convergence
        conv = ConvergenceTracker.parse(log) if os.path.exists(log) else {}
        # 04 / 09 energy + latency (small batch so QCNN doesn't take minutes)
        sample = data["X_test"][:1]
        energy = EnergyTracker.measure(model, sample, n_iters=10)
        latency = LatencyTracker.measure(model, sample, n_iters=10,
                                         target_label="x86_cpu_sim")
        # 06 per-class recall — needs predictions
        with torch.no_grad():
            X_t = torch.as_tensor(data["X_test"], dtype=torch.float64)
            probs = model(X_t).cpu().numpy()
        y_pred = (probs >= 0.5).astype(np.int64)
        recall = PerClassRecallTracker.measure(data["y_multi_test"], y_pred)
        # 10 privacy proxy
        eps = PrivacyProxyTracker.epsilon_equivalent(model.state_dict())

        # 05 carbon — short-context demo (would normally wrap training)
        with CarbonTracker() as ct:
            with torch.no_grad():
                _ = model(X_t[:64])
        carbon = ct.report()

        # rare-class avg
        rare = ["MITM", "Fingerprinting", "Ransomware", "XSS", "Port_Scanning"]
        rare_mean = float(np.mean(
            [recall[c] for c in rare if c in recall])) if recall else float("nan")

        row = {
            "run_id": run_id,
            "params": params,
            "bytes_per_upload": comm,
            "latency_ms_mean": latency["latency_ms_mean"],
            "latency_ms_p95": latency["latency_ms_p95"],
            "energy_mJ_per_inference": energy["energy_mJ_per_inference"],
            "carbon_demo_gCO2eq_per_64_inferences": carbon["gCO2eq"],
            "epsilon_equivalent": eps,
            "rare_class_recall_mean": rare_mean,
            "final_f1_from_log": conv.get("final_f1", float("nan")),
            "rounds_to_F1=0.85": conv.get("rounds_to_target", "n/a"),
        }
        rows.append(row)

        print(f"\n[{run_id}]")
        for k, v in row.items():
            print(f"  {k:35s} {v}")

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()
