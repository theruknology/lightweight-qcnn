"""Load Edge-IIoTset (or synthetic) CSV into features + binary labels.

Binary labels: Normal=0, any attack=1.
Drops non-numeric/object feature columns (keeps Attack_type as label).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_COL = "Attack_type"
NORMAL_LABEL = "Normal"


@dataclass
class LoadedData:
    X: np.ndarray            # (N, F) float64
    y_binary: np.ndarray     # (N,)  int64 0/1
    y_multi: np.ndarray      # (N,)  object class strings
    feature_names: list[str]


def load_csv(path: str) -> LoadedData:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    if LABEL_COL not in df.columns:
        raise ValueError(f"Missing '{LABEL_COL}' column in {path}")
    y_multi = df[LABEL_COL].astype(str).to_numpy()
    y_binary = (y_multi != NORMAL_LABEL).astype(np.int64)
    feat_df = df.drop(columns=[LABEL_COL])
    feat_df = feat_df.select_dtypes(include=[np.number]).astype(np.float64)
    feat_df = feat_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X = feat_df.to_numpy()
    return LoadedData(
        X=X,
        y_binary=y_binary,
        y_multi=y_multi,
        feature_names=list(feat_df.columns),
    )


# =============================================================================
# Real Edge-IIoTset preprocessing
# =============================================================================

REAL_DROP_COLS = [
    "frame.time", "ip.src_host", "ip.dst_host",
    "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
    "http.file_data", "http.request.full_uri",
    "icmp.transmit_timestamp", "http.request.uri.query",
    "tcp.options", "tcp.payload",
    "tcp.srcport", "tcp.dstport", "udp.port", "mqtt.msg",
]

REAL_DUMMY_COLS = [
    "http.request.method", "http.referer", "http.request.version",
    "dns.qry.name.len", "mqtt.conack.flags", "mqtt.protoname", "mqtt.topic",
]


def load_real_dataset(
    path: str = "data/raw/Edge-IIoTset dataset/Selected dataset for ML and DL/DNN-EdgeIIoT-dataset.csv",
    n_sample: int = 60000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Official Edge-IIoTset preprocessing -> stratified subsample.

    Steps (a)-(j) per spec:
      a) read CSV
      b) drop string/IP/timestamp identifier columns
      c) dropna; d) drop_duplicates
      e) print Attack_type counts
      f) get_dummies on 7 categorical columns
      g) split off Attack_type/Attack_label
      h) stratified subsample to ``n_sample`` rows
      i) print final shape
      j) return X (float64), y_multi (str), y_binary (int64), feature_names
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Real dataset not found at: {path}")

    print(f"[real] reading {path}")
    df = pd.read_csv(path, low_memory=False)
    print(f"[real] raw shape: {df.shape}")

    # b) drop identifier columns
    drop_present = [c for c in REAL_DROP_COLS if c in df.columns]
    df = df.drop(columns=drop_present)
    print(f"[real] dropped {len(drop_present)} identifier cols; shape now {df.shape}")

    # c) dropna  d) drop_duplicates
    before = len(df)
    df.dropna(axis=0, how="any", inplace=True)
    df.drop_duplicates(keep="first", inplace=True)
    print(f"[real] dropna + drop_duplicates: {before} -> {len(df)} rows")

    # e) class distribution before encoding
    print("[real] Attack_type distribution (pre-encoding):")
    counts_full = df["Attack_type"].value_counts()
    for k, v in counts_full.items():
        print(f"    {k:25s} {int(v)}")

    # f) one-hot encode 7 categorical columns
    dummy_present = [c for c in REAL_DUMMY_COLS if c in df.columns]
    if dummy_present:
        for col in dummy_present:
            df[col] = df[col].astype(str)
        df = pd.get_dummies(df, columns=dummy_present, prefix=dummy_present,
                            prefix_sep="-", dtype=np.float64)
        print(f"[real] one-hot encoded {len(dummy_present)} cols; shape now {df.shape}")

    # g) split labels
    y_multi_full = df["Attack_type"].astype(str).to_numpy()
    y_binary_full = df["Attack_label"].astype(np.int64).to_numpy()
    feat_df = df.drop(columns=["Attack_type", "Attack_label"])

    # Coerce remaining object/bool columns to numeric.
    for col in feat_df.columns:
        if feat_df[col].dtype == bool:
            feat_df[col] = feat_df[col].astype(np.float64)
        elif feat_df[col].dtype == object:
            feat_df[col] = pd.to_numeric(feat_df[col], errors="coerce")
    feat_df = feat_df.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float64)

    # h) stratified subsample on Attack_type
    if n_sample is not None and n_sample < len(feat_df):
        from sklearn.model_selection import train_test_split as _tts
        idx = np.arange(len(feat_df))
        keep_idx, _ = _tts(
            idx,
            train_size=n_sample,
            random_state=seed,
            stratify=y_multi_full,
        )
        feat_df = feat_df.iloc[keep_idx].reset_index(drop=True)
        y_multi = y_multi_full[keep_idx]
        y_binary = y_binary_full[keep_idx]
        print(f"[real] stratified subsample {len(feat_df)} rows (target {n_sample})")
        print("[real] Attack_type distribution (post-subsample):")
        sample_counts = pd.Series(y_multi).value_counts()
        for k in counts_full.index:
            sv = int(sample_counts.get(k, 0))
            full_pct = float(counts_full[k]) / float(len(y_multi_full)) * 100.0
            samp_pct = sv / float(len(y_multi)) * 100.0 if len(y_multi) else 0.0
            print(f"    {k:25s} {sv:8d}   full%={full_pct:6.3f}  sample%={samp_pct:6.3f}")
    else:
        y_multi = y_multi_full
        y_binary = y_binary_full

    X = feat_df.to_numpy().astype(np.float64)
    feature_names = list(feat_df.columns)
    print(f"[real] final feature matrix: {X.shape}  (N_features={X.shape[1]})")
    return X, y_multi, y_binary, feature_names


def train_test_split_data(
    data: LoadedData,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified split. Returns X_tr, X_te, yb_tr, yb_te, ym_tr, ym_te."""
    idx = np.arange(len(data.X))
    tr, te = train_test_split(
        idx,
        test_size=test_size,
        random_state=seed,
        stratify=data.y_binary,
    )
    return (
        data.X[tr], data.X[te],
        data.y_binary[tr], data.y_binary[te],
        data.y_multi[tr], data.y_multi[te],
    )
