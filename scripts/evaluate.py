"""Aggregate run logs under results/logs/ and print a comparison table."""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    from tabulate import tabulate
    _HAS_TAB = True
except Exception:
    _HAS_TAB = False

try:
    import torch
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False


def infer_model(run_id: str) -> str:
    if run_id.startswith("qcnn_fed"):
        return "Distributed QCNN"
    if run_id.startswith("qcnn_central"):
        return "Centralized QCNN"
    if run_id.startswith("classical_fed"):
        return "Classical FedAvg CNN"
    if run_id.startswith("classical"):
        return "Classical CNN"
    return run_id.split("_")[0]


def count_params(models_dir: str, run_id: str) -> str:
    if not _HAS_TORCH:
        return "?"
    candidates = [
        os.path.join(models_dir, f"{run_id}_global_model.pt"),
        os.path.join(models_dir, f"{run_id}_model.pt"),
        os.path.join(models_dir, f"{run_id}.pt"),
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                sd = torch.load(p, map_location="cpu", weights_only=True)
            except Exception:
                try:
                    sd = torch.load(p, map_location="cpu")
                except Exception:
                    return "?"
            try:
                if hasattr(sd, "values"):
                    return str(sum(t.numel() for t in sd.values() if hasattr(t, "numel")))
            except Exception:
                return "?"
    return "?"


def last_row(csv_path: str) -> dict[str, str]:
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return rows[-1] if rows else {}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", type=str, default="results/")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logs_dir = os.path.join(args.results_dir, "logs")
    models_dir = os.path.join(args.results_dir, "models")

    if not os.path.isdir(logs_dir):
        print(f"No logs directory at {logs_dir}")
        return

    csv_files = sorted(glob.glob(os.path.join(logs_dir, "*_metrics.csv")))
    if not csv_files:
        print(f"No metrics CSVs in {logs_dir}")
        return

    headers = ["run_id", "model", "params", "accuracy", "f1",
               "auroc", "aupr", "false_alarm_rate"]
    table = []
    for path in csv_files:
        fname = os.path.basename(path)
        run_id = fname[:-len("_metrics.csv")]
        row = last_row(path)
        table.append([
            run_id,
            infer_model(run_id),
            count_params(models_dir, run_id),
            row.get("accuracy", ""),
            row.get("f1", ""),
            row.get("auroc", ""),
            row.get("aupr", ""),
            row.get("false_alarm_rate", ""),
        ])

    if _HAS_TAB:
        print(tabulate(table, headers=headers, tablefmt="github"))
    else:
        widths = [max(len(str(h)), max((len(str(r[i])) for r in table), default=0))
                  for i, h in enumerate(headers)]
        def _fmt(row): return "  ".join(str(c).ljust(widths[i]) for i, c in enumerate(row))
        print(_fmt(headers))
        print("  ".join("-" * w for w in widths))
        for r in table:
            print(_fmt(r))


if __name__ == "__main__":
    main()
