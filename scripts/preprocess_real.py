"""End-to-end real-dataset preprocessing for the QCNN pipeline.

Steps:
  1. load_real_dataset (drop ID cols, dropna, dedup, dummy, stratified subsample)
  2. 70/15/15 stratified split on Attack_type
  3. Fit PCAReducer on TRAIN only -> save scaler.pkl + pca.pkl
  4. Transform train/val/test into 8-D PCA space in [-1, 1]
  5. Build Dirichlet non-IID federated shards on the train split
  6. Save:
        data/processed/real_processed.npz   (X_train, X_val, X_test, y_train, y_val, y_test,
                                              y_multi_train, y_multi_val, y_multi_test)
        data/processed/federated_shards.npz (allow_pickle=True; key='shards')
  7. Print final summary.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sklearn.model_selection import train_test_split

from src.preprocessing.loader import load_real_dataset
from src.preprocessing.pca_reducer import PCAReducer
from src.preprocessing.partitioner import create_real_federated_shards

PROCESSED_DIR = os.path.join("data", "processed")
SCALER_PATH = os.path.join(PROCESSED_DIR, "scaler.pkl")
PCA_PATH = os.path.join(PROCESSED_DIR, "pca.pkl")
DATA_NPZ = os.path.join(PROCESSED_DIR, "real_processed.npz")
SHARDS_NPZ = os.path.join(PROCESSED_DIR, "federated_shards.npz")


def _stratified_split_70_15_15(X, y_bin, y_multi, seed=42):
    idx = np.arange(len(X))
    train_idx, hold_idx = train_test_split(
        idx, train_size=0.70, random_state=seed, stratify=y_multi,
    )
    # Split the 30% holdout into 15/15 (i.e., 50/50 of holdout).
    val_idx, test_idx = train_test_split(
        hold_idx, train_size=0.50, random_state=seed, stratify=y_multi[hold_idx],
    )
    return train_idx, val_idx, test_idx


def _entropy(counts):
    p = np.asarray(counts, dtype=np.float64)
    s = p.sum()
    if s <= 0:
        return 0.0
    p = p / s
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    t0 = time.time()
    X, y_multi, y_bin, feature_names = load_real_dataset()
    n_features_pre_pca = X.shape[1]
    print(f"[main] load took {time.time() - t0:.1f}s")

    # 70/15/15 stratified
    print("[main] stratified 70/15/15 split on Attack_type")
    tr_idx, va_idx, te_idx = _stratified_split_70_15_15(X, y_bin, y_multi)
    X_tr, X_va, X_te = X[tr_idx], X[va_idx], X[te_idx]
    yb_tr, yb_va, yb_te = y_bin[tr_idx], y_bin[va_idx], y_bin[te_idx]
    ym_tr, ym_va, ym_te = y_multi[tr_idx], y_multi[va_idx], y_multi[te_idx]
    print(f"[main] train={X_tr.shape} val={X_va.shape} test={X_te.shape}")

    # PCA
    print("[main] fitting PCAReducer on TRAIN only")
    reducer = PCAReducer(n_components=8).fit(X_tr)
    Xp_tr = reducer.transform(X_tr)
    Xp_va = reducer.transform(X_va)
    Xp_te = reducer.transform(X_te)
    reducer.save(SCALER_PATH, PCA_PATH)
    print(f"[main] PCA: {n_features_pre_pca} -> 8 dims; saved scaler.pkl & pca.pkl")

    # Federated shards on PCA-reduced TRAIN
    print("[main] building federated shards (Dirichlet)")
    shards, info = create_real_federated_shards(
        X=Xp_tr, y_multi=ym_tr, y_binary=yb_tr,
        n_clients=5, alpha=0.5, val_frac=0.15, seed=42,
    )

    # Save processed
    np.savez_compressed(
        DATA_NPZ,
        X_train=Xp_tr, X_val=Xp_va, X_test=Xp_te,
        y_train=yb_tr, y_val=yb_va, y_test=yb_te,
        y_multi_train=ym_tr, y_multi_val=ym_va, y_multi_test=ym_te,
    )
    print(f"[save] {DATA_NPZ}")

    np.savez(
        SHARDS_NPZ,
        shards=np.array(shards, dtype=object),
        info=np.array(info, dtype=object),
    )
    print(f"[save] {SHARDS_NPZ}")

    # ----------------- Summary -----------------
    print("\n=========== PREPROCESS SUMMARY ===========")
    print(f"Total rows after preprocessing : {len(X)}")
    print(f"Features pre-PCA               : {n_features_pre_pca}")
    print(f"Features post-PCA              : 8")

    print("\nClass distribution per split (Attack_type counts):")
    classes = sorted(set(ym_tr.tolist()))
    print(f"  {'class':25s} {'train':>8} {'val':>6} {'test':>6}")
    for c in classes:
        ntr = int((ym_tr == c).sum())
        nva = int((ym_va == c).sum())
        nte = int((ym_te == c).sum())
        print(f"  {c:25s} {ntr:>8} {nva:>6} {nte:>6}")

    print("\nBinary label balance:")
    print(f"  train pos%={float(np.mean(yb_tr)) * 100:5.2f}  "
          f"val pos%={float(np.mean(yb_va)) * 100:5.2f}  "
          f"test pos%={float(np.mean(yb_te)) * 100:5.2f}")

    print("\nFederated client breakdown (lower entropy = more non-IID):")
    print(f"  alpha used: {info['alpha']}")
    print(f"  uniform entropy reference = ln(C) = {float(np.log(len(info['classes']))):.4f}")
    print(f"  {'cid':>3} {'dominant':>22} {'n_train':>8} {'n_val':>6} {'entropy':>8}")
    for b in info["per_client"]:
        print(f"  {b['client_id']:>3} {b['dominant'][:22]:>22} "
              f"{b['n_train']:>8} {b['n_val']:>6} {b['entropy']:>8.4f}")
    print(f"  mean entropy across clients : {float(np.mean(info['entropies'])):.4f}")
    print("==========================================")


if __name__ == "__main__":
    main()
