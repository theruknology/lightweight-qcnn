"""Run distributed federated training of the QCNN on IIoT data.

Usage:
    venv/bin/python scripts/train_distributed.py [args]
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import os
import sys

import numpy as np
import torch

# Ensure project root importable when run from anywhere.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

torch.set_default_dtype(torch.float64)

from src.preprocessing.loader import load_csv, train_test_split_data  # noqa: E402
from src.preprocessing.pca_reducer import PCAReducer  # noqa: E402
from src.preprocessing.partitioner import get_federated_shards  # noqa: E402
from src.quantum.qcnn_model import QCNNModel  # noqa: E402
from src.federated.simulation import run_simulation  # noqa: E402

try:
    from tqdm import tqdm  # noqa: F401
    _HAS_TQDM = True
except Exception:
    _HAS_TQDM = False


def _default_run_id() -> str:
    return "qcnn_fed_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Distributed (federated) QCNN training.")
    p.add_argument("--n_clients", type=int, default=5)
    p.add_argument("--n_rounds", type=int, default=10)
    p.add_argument("--n_qubits", type=int, default=8)
    p.add_argument(
        "--data_path", type=str,
        default="data/synthetic/iiot_synthetic.csv",
    )
    p.add_argument("--results_dir", type=str, default="results/")
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--local_epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run_id", type=str, default=None)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--data_source", choices=["synthetic", "real"], default="real")
    p.add_argument("--processed_dir", type=str, default="data/processed")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    assert args.batch_size <= 32, "batch_size capped at 32 for quantum forward passes"
    assert args.n_qubits <= 8, "max 8 qubits (CPU constraint)"

    run_id = args.run_id or _default_run_id()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    logs_dir = os.path.join(args.results_dir, "logs")
    models_dir = os.path.join(args.results_dir, "models")
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    print(f"[setup] run_id={run_id}")
    if args.data_source == "real":
        data_npz = os.path.join(args.processed_dir, "real_processed.npz")
        shards_npz = os.path.join(args.processed_dir, "federated_shards.npz")
        if not os.path.exists(data_npz) or not os.path.exists(shards_npz):
            raise FileNotFoundError(
                f"Real preprocessed files missing. Run scripts/preprocess_real.py first. "
                f"Looked for: {data_npz}, {shards_npz}"
            )
        print(f"[setup] loading processed real data from {args.processed_dir}")
        d = np.load(data_npz, allow_pickle=True)
        X_te_p = d["X_test"].astype(np.float64)
        yb_te = d["y_test"].astype(np.int64)
        s_blob = np.load(shards_npz, allow_pickle=True)
        shards_list = list(s_blob["shards"])
        print(f"[setup] real PCA test shape={X_te_p.shape}; n_clients_loaded={len(shards_list)}")
        if len(shards_list) != args.n_clients:
            print(f"[setup] WARNING: --n_clients={args.n_clients} != "
                  f"saved {len(shards_list)}; using saved value.")
        for s in shards_list:
            print(f"[shard {s['client_id']}] n_train={len(s['X_train'])} "
                  f"n_val={len(s['X_val'])} dom={s['dominant_class']}")
    else:
        print(f"[setup] loading {args.data_path}")
        data = load_csv(args.data_path)
        X_tr, X_te, yb_tr, yb_te, ym_tr, _ym_te = train_test_split_data(
            data, test_size=0.2, seed=args.seed
        )
        print(f"[setup] train={X_tr.shape} test={X_te.shape}")

        pca = PCAReducer(n_components=args.n_qubits).fit(X_tr)
        X_tr_p = pca.transform(X_tr)
        X_te_p = pca.transform(X_te)
        print(f"[setup] pca -> train={X_tr_p.shape} test={X_te_p.shape}")

        fed = get_federated_shards(
            X_train=X_tr_p,
            y_binary_train=yb_tr,
            y_multi_train=ym_tr,
            X_test=X_te_p,
            y_test=yb_te,
            n_clients=args.n_clients,
            alpha=args.alpha,
            seed=args.seed,
        )
        shards_list = fed.shards
        for s in shards_list:
            print(f"[shard {s['client_id']}] n_train={len(s['X_train'])} "
                  f"n_val={len(s['X_val'])} dom={s['dominant_class']}")

    def model_factory():
        return QCNNModel(n_qubits=args.n_qubits)

    server, logs = run_simulation(
        shards=shards_list,
        model_factory=model_factory,
        n_rounds=args.n_rounds,
        lr=args.lr,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        X_test=X_te_p,
        y_test=yb_te,
        weighted_avg=True,
        verbose=True,
    )

    metrics_path = os.path.join(logs_dir, f"{run_id}_metrics.csv")
    fields = [
        "round_idx", "n_aggregated", "n_skipped", "mean_local_loss",
        "accuracy", "f1", "auroc", "aupr", "false_alarm_rate",
    ]
    with open(metrics_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for log in logs:
            tm = log.test_metrics or {}
            w.writerow({
                "round_idx": log.round_idx,
                "n_aggregated": log.n_aggregated,
                "n_skipped": log.n_skipped,
                "mean_local_loss": log.mean_local_loss,
                "accuracy": tm.get("accuracy", ""),
                "f1": tm.get("f1", ""),
                "auroc": tm.get("auroc", ""),
                "aupr": tm.get("aupr", ""),
                "false_alarm_rate": tm.get("false_alarm_rate", ""),
            })
    print(f"[save] metrics -> {metrics_path}")

    model_path = os.path.join(models_dir, f"{run_id}_global_model.pt")
    torch.save(server.global_model.state_dict(), model_path)
    print(f"[save] model   -> {model_path}")

    final_metrics = logs[-1].test_metrics if logs else {}
    print(f"[final] metrics={final_metrics}")


if __name__ == "__main__":
    main()
