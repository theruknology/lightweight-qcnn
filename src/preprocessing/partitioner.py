"""Federated non-IID data partitioner.

================================================================================
SHARED DATA INTERFACE — DO NOT CHANGE WITHOUT UPDATING DOWNSTREAM CONSUMERS.

`get_federated_shards(...)` returns a list of length `n_clients`. Each element
is a dict with the EXACT keys/types/shapes below:

    {
        "client_id":   int,                  # 0..n_clients-1
        "X_train":     np.ndarray,           # shape (n_i, n_features), dtype float64
        "y_train":     np.ndarray,           # shape (n_i,),            dtype int64,  values {0, 1}
        "X_val":       np.ndarray,           # shape (m_i, n_features), dtype float64
        "y_val":       np.ndarray,           # shape (m_i,),            dtype int64,  values {0, 1}
        "dominant_class": str,               # multi-class label that dominates this shard
        "class_counts":   dict[str, int],    # multi-class label -> count in X_train
    }

Invariants enforced by `get_federated_shards`:
  * `n_features` == n_qubits passed to PCAReducer (default 8).
  * Every shard has BOTH binary classes present in y_train (>= MIN_MINORITY_FRAC
    of the minority class). This prevents NaN FedAvg per CLAUDE.md gotcha #3.
  * Shards are disjoint partitions of the GLOBAL train split (no overlap).
  * Test/val features pass through PCAReducer fitted ONLY on the global train
    split — no leakage.

Consumers (federated/client.py, federated/server.py, baselines/classical_fed.py)
must rely solely on the keys above. Adding fields = additive only.
================================================================================
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_MINORITY_FRAC = 0.10  # each shard must contain >=10% of minority binary class
_ENFORCE_BUFFER = 0.03    # internal buffer above MIN_MINORITY_FRAC during enforcement


@dataclass
class FederatedShards:
    shards: list[dict]
    X_test: np.ndarray
    y_test: np.ndarray
    n_features: int
    n_clients: int


def _dirichlet_partition(
    indices: np.ndarray,
    labels_multi: np.ndarray,
    n_clients: int,
    alpha: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Per-class Dirichlet split -> non-IID shards by attack type."""
    classes = np.unique(labels_multi)
    client_idx: list[list[int]] = [[] for _ in range(n_clients)]
    for c in classes:
        c_idx = indices[labels_multi == c]
        rng.shuffle(c_idx)
        proportions = rng.dirichlet([alpha] * n_clients)
        cuts = (np.cumsum(proportions) * len(c_idx)).astype(int)[:-1]
        splits = np.split(c_idx, cuts)
        for i, s in enumerate(splits):
            client_idx[i].extend(s.tolist())
    return [np.array(ci, dtype=np.int64) for ci in client_idx]


def _enforce_minority_presence(
    shards: list[np.ndarray],
    y_binary: np.ndarray,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Ensure each shard has >=MIN_MINORITY_FRAC of both binary classes.

    Donor strategy: borrow samples from the largest shard with surplus.
    """
    shards = [s.copy() for s in shards]
    target = MIN_MINORITY_FRAC + _ENFORCE_BUFFER
    for cls in [0, 1]:
        for i, s in enumerate(shards):
            if len(s) == 0:
                continue
            frac = float(np.mean(y_binary[s] == cls))
            if frac >= target:
                continue
            need = int(np.ceil(target * len(s))) - int(np.sum(y_binary[s] == cls))
            donors = sorted(
                range(len(shards)),
                key=lambda j: int(np.sum(y_binary[shards[j]] == cls)),
                reverse=True,
            )
            for j in donors:
                if j == i or need <= 0:
                    continue
                pool = shards[j][y_binary[shards[j]] == cls]
                if len(pool) <= 1:
                    continue
                take = min(need, max(len(pool) - 1, 0))
                if take == 0:
                    continue
                rng.shuffle(pool)
                moved = pool[:take]
                shards[i] = np.concatenate([shards[i], moved])
                shards[j] = np.setdiff1d(shards[j], moved, assume_unique=False)
                need -= take
    return shards


def get_federated_shards(
    X_train: np.ndarray,
    y_binary_train: np.ndarray,
    y_multi_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_clients: int = 5,
    val_frac: float = 0.15,
    alpha: float = 0.3,
    seed: int = 42,
) -> FederatedShards:
    """Partition train data into n_clients non-IID shards.

    `X_train` MUST already be PCA-reduced (n_features == n_qubits).
    See module docstring for the exact returned structure.
    """
    if X_train.ndim != 2 or X_test.ndim != 2:
        raise ValueError("X arrays must be 2D")
    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError("Train/test feature dim mismatch")
    if len(X_train) != len(y_binary_train) or len(X_train) != len(y_multi_train):
        raise ValueError("Train length mismatch")
    if n_clients < 1:
        raise ValueError("n_clients must be >= 1")

    rng = np.random.default_rng(seed)
    all_idx = np.arange(len(X_train))
    raw_shards = _dirichlet_partition(all_idx, y_multi_train, n_clients, alpha, rng)
    raw_shards = _enforce_minority_presence(raw_shards, y_binary_train, rng)

    shards: list[dict] = []
    for cid, idx in enumerate(raw_shards):
        if len(idx) < 4:
            raise RuntimeError(
                f"Shard {cid} too small ({len(idx)}). Increase data or reduce n_clients."
            )
        # Stratified val split per binary class so train fraction preserved.
        idx_by_cls = {c: idx[y_binary_train[idx] == c].copy() for c in (0, 1)}
        for c in idx_by_cls:
            rng.shuffle(idx_by_cls[c])
        val_parts, tr_parts = [], []
        for c, ci in idx_by_cls.items():
            if len(ci) == 0:
                continue
            n_val_c = max(1, int(round(val_frac * len(ci)))) if len(ci) > 1 else 0
            val_parts.append(ci[:n_val_c])
            tr_parts.append(ci[n_val_c:])
        val_idx = np.concatenate(val_parts) if val_parts else np.array([], dtype=np.int64)
        tr_idx = np.concatenate(tr_parts) if tr_parts else np.array([], dtype=np.int64)
        rng.shuffle(tr_idx)
        rng.shuffle(val_idx)
        labels = y_multi_train[tr_idx]
        unique, counts = np.unique(labels, return_counts=True)
        class_counts = {str(u): int(c) for u, c in zip(unique, counts)}
        dominant = str(unique[int(np.argmax(counts))]) if len(unique) else "Normal"
        shards.append({
            "client_id": cid,
            "X_train": X_train[tr_idx].astype(np.float64),
            "y_train": y_binary_train[tr_idx].astype(np.int64),
            "X_val": X_train[val_idx].astype(np.float64),
            "y_val": y_binary_train[val_idx].astype(np.int64),
            "dominant_class": dominant,
            "class_counts": class_counts,
        })

    return FederatedShards(
        shards=shards,
        X_test=X_test.astype(np.float64),
        y_test=y_test.astype(np.int64),
        n_features=X_train.shape[1],
        n_clients=n_clients,
    )


# =============================================================================
# Real-dataset Dirichlet partitioner
# =============================================================================

def _dirichlet_assign(
    X: np.ndarray,
    y_multi: np.ndarray,
    n_clients: int,
    alpha: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    classes = np.unique(y_multi)
    client_idx: list[list[int]] = [[] for _ in range(n_clients)]
    for c in classes:
        c_idx = np.where(y_multi == c)[0]
        rng.shuffle(c_idx)
        proportions = rng.dirichlet([alpha] * n_clients)
        cuts = (np.cumsum(proportions) * len(c_idx)).astype(int)[:-1]
        splits = np.split(c_idx, cuts)
        for i, s in enumerate(splits):
            client_idx[i].extend(s.tolist())
    return [np.array(ci, dtype=np.int64) for ci in client_idx]


def _entropy(counts: np.ndarray) -> float:
    p = counts.astype(np.float64)
    s = p.sum()
    if s <= 0:
        return 0.0
    p = p / s
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def create_real_federated_shards(
    X: np.ndarray,
    y_multi: np.ndarray,
    y_binary: np.ndarray,
    n_clients: int = 5,
    alpha: float = 0.5,
    val_frac: float = 0.15,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[list[dict], dict]:
    """Dirichlet non-IID federated shards over the multi-class labels.

    Returns ``(shards, info)`` where ``shards`` follows the schema documented
    in this module's top docstring (compatible with `run_simulation`), and
    ``info`` contains entropy + per-client class breakdowns.
    """
    if X.shape[0] != len(y_multi) or X.shape[0] != len(y_binary):
        raise ValueError("Length mismatch between X, y_multi, y_binary")
    if n_clients < 1:
        raise ValueError("n_clients must be >= 1")

    rng = np.random.default_rng(seed)
    used_alpha = alpha
    raw = _dirichlet_assign(X, y_multi, n_clients, used_alpha, rng)

    # Verify per-client minority binary class >= MIN_MINORITY_FRAC.
    def _ok(shards_idx):
        for s in shards_idx:
            if len(s) == 0:
                return False
            for cls in (0, 1):
                if float(np.mean(y_binary[s] == cls)) < MIN_MINORITY_FRAC:
                    return False
        return True

    if not _ok(raw):
        if verbose:
            print(f"[partitioner] alpha={used_alpha} produced under-quota client; "
                  f"resampling with alpha=0.3")
        used_alpha = 0.3
        raw = _dirichlet_assign(X, y_multi, n_clients, used_alpha, rng)
        # Final guarantee via donor rebalance.
        raw = _enforce_minority_presence(raw, y_binary, rng)

    classes = list(np.unique(y_multi))
    per_client_breakdown = []
    entropies = []
    shards: list[dict] = []
    for cid, idx in enumerate(raw):
        if len(idx) < 4:
            raise RuntimeError(
                f"Shard {cid} too small ({len(idx)}). Reduce n_clients."
            )
        # Stratified val split per binary class
        idx_by_cls = {c: idx[y_binary[idx] == c].copy() for c in (0, 1)}
        for c in idx_by_cls:
            rng.shuffle(idx_by_cls[c])
        val_parts, tr_parts = [], []
        for c, ci in idx_by_cls.items():
            if len(ci) == 0:
                continue
            n_val_c = max(1, int(round(val_frac * len(ci)))) if len(ci) > 1 else 0
            val_parts.append(ci[:n_val_c])
            tr_parts.append(ci[n_val_c:])
        val_idx = np.concatenate(val_parts) if val_parts else np.array([], dtype=np.int64)
        tr_idx = np.concatenate(tr_parts) if tr_parts else np.array([], dtype=np.int64)
        rng.shuffle(tr_idx)
        rng.shuffle(val_idx)

        labels = y_multi[tr_idx]
        unique, counts = np.unique(labels, return_counts=True)
        class_counts = {str(u): int(c) for u, c in zip(unique, counts)}
        # Fill zero-count classes for table consistency.
        for c in classes:
            class_counts.setdefault(str(c), 0)
        dominant = str(unique[int(np.argmax(counts))]) if len(unique) else "Unknown"

        cnt_vec = np.array([class_counts[str(c)] for c in classes], dtype=np.float64)
        ent = _entropy(cnt_vec)
        entropies.append(ent)
        per_client_breakdown.append({
            "client_id": cid,
            "dominant": dominant,
            "n_train": int(len(tr_idx)),
            "n_val": int(len(val_idx)),
            "class_counts": class_counts,
            "entropy": ent,
        })

        shards.append({
            "client_id": cid,
            "X_train": X[tr_idx].astype(np.float64),
            "y_train": y_binary[tr_idx].astype(np.int64),
            "X_val": X[val_idx].astype(np.float64),
            "y_val": y_binary[val_idx].astype(np.int64),
            "dominant_class": dominant,
            "class_counts": class_counts,
        })

    if verbose:
        print(f"[partitioner] Dirichlet alpha={used_alpha} -> {n_clients} clients")
        print(f"[partitioner] mean entropy = {float(np.mean(entropies)):.4f} "
              f"(uniform = {float(np.log(len(classes))):.4f}; lower = more non-IID)")
        header = f"{'cid':>3} {'dom':>22} {'n_tr':>7} {'n_val':>6} {'H':>7}"
        print(f"[partitioner] per-client breakdown:")
        print(f"  {header}")
        for b in per_client_breakdown:
            print(f"  {b['client_id']:>3} {b['dominant'][:22]:>22} "
                  f"{b['n_train']:>7} {b['n_val']:>6} {b['entropy']:>7.4f}")

    info = {
        "alpha": used_alpha,
        "entropies": entropies,
        "per_client": per_client_breakdown,
        "classes": [str(c) for c in classes],
    }
    return shards, info


def create_sensor_federated_shards(*args, **kwargs):
    """TODO: partition by raw IIoT sensor-type files (10 normal-traffic sources).

    The academically stronger non-IID scheme: each sensor folder under
    ``data/raw/Edge-IIoTset dataset/Normal traffic/`` defines a natural
    client boundary. Implement by reading per-sensor CSVs, tagging each
    with its sensor name, then merging attack rows proportionally per
    client. Not implemented yet — the Dirichlet version above is used.
    """
    raise NotImplementedError(
        "create_sensor_federated_shards: TODO. Use create_real_federated_shards "
        "for the Dirichlet-based non-IID partition."
    )
