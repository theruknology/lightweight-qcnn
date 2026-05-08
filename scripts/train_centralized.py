"""Centralized training entry point for QCNN or ClassicalCNN baselines.

Run:
    venv/bin/python scripts/train_centralized.py --model qcnn --epochs 5
    venv/bin/python scripts/train_centralized.py --model classical_cnn --epochs 5
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

# Make ``src`` importable when running from project root.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.baselines.classical_cnn import ClassicalCNN
from src.evaluation.benchmarker import count_parameters, run_centralized
from src.preprocessing.loader import load_csv, train_test_split_data
from src.preprocessing.pca_reducer import PCAReducer
from src.quantum.qcnn_model import QCNNModel


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Centralized QCNN / Classical CNN training.")
    p.add_argument("--model", choices=["qcnn", "classical_cnn"], default="qcnn")
    p.add_argument("--n_qubits", type=int, default=8)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument(
        "--data_path",
        type=str,
        default="data/synthetic/iiot_synthetic.csv",
    )
    p.add_argument("--results_dir", type=str, default="results/")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run_id", type=str, default=None)
    p.add_argument("--data_source", choices=["synthetic", "real"], default="real")
    p.add_argument("--processed_dir", type=str, default="data/processed")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    torch.set_default_dtype(torch.float64)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.batch_size > 32:
        print(f"[train_centralized] Capping batch_size {args.batch_size} -> 32 (CLAUDE.md constraint).")
        args.batch_size = 32

    if args.run_id is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        prefix = "qcnn_central" if args.model == "qcnn" else "classical"
        args.run_id = f"{prefix}_{ts}"

    logs_dir = os.path.join(args.results_dir, "logs")
    models_dir = os.path.join(args.results_dir, "models")
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    log_csv = os.path.join(logs_dir, f"{args.run_id}_metrics.csv")
    model_path = os.path.join(models_dir, f"{args.run_id}_global_model.pt")

    print(f"[train_centralized] run_id={args.run_id} model={args.model}")
    print(f"[train_centralized] data_path={args.data_path}")

    if args.data_source == "real":
        data_npz = os.path.join(args.processed_dir, "real_processed.npz")
        if not os.path.exists(data_npz):
            raise FileNotFoundError(
                f"{data_npz} missing. Run scripts/preprocess_real.py first."
            )
        print(f"[train_centralized] loading real data from {data_npz}")
        d = np.load(data_npz, allow_pickle=True)
        X_tr_p = d["X_train"].astype(np.float64)
        X_te_p = d["X_test"].astype(np.float64)
        yb_tr = d["y_train"].astype(np.int64)
        yb_te = d["y_test"].astype(np.int64)
    else:
        data = load_csv(args.data_path)
        X_tr, X_te, yb_tr, yb_te, _ym_tr, _ym_te = train_test_split_data(
            data, test_size=0.2, seed=args.seed
        )
        reducer = PCAReducer(n_components=args.n_qubits)
        X_tr_p = reducer.fit_transform(X_tr)
        X_te_p = reducer.transform(X_te)

    print(
        f"[train_centralized] train shape={X_tr_p.shape} test shape={X_te_p.shape} "
        f"pos_ratio_train={float(np.mean(yb_tr)):.3f} pos_ratio_test={float(np.mean(yb_te)):.3f}"
    )

    if args.model == "qcnn":
        model = QCNNModel(n_qubits=args.n_qubits)
    else:
        model = ClassicalCNN(n_features=args.n_qubits)

    n_params = count_parameters(model)
    print(f"[train_centralized] model={args.model} trainable_params={n_params}")

    model, history = run_centralized(
        model=model,
        X_train=X_tr_p,
        y_train=yb_tr.astype(np.float64),
        X_test=X_te_p,
        y_test=yb_te.astype(np.int64),
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        log_csv_path=log_csv,
        verbose=True,
    )

    torch.save(model.state_dict(), model_path)
    print(f"[train_centralized] saved model -> {model_path}")
    print(f"[train_centralized] saved log   -> {log_csv}")

    if history:
        final = history[-1]
        final_metrics = {
            k: final[k]
            for k in ("accuracy", "f1", "auroc", "aupr", "false_alarm_rate")
        }
        print(f"[train_centralized] final test metrics: {final_metrics}")
    else:
        print("[train_centralized] no epochs completed (training aborted).")


if __name__ == "__main__":
    main()
