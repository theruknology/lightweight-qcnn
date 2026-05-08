"""Generate synthetic IIoT-like dataset mimicking Edge-IIoTset schema.

Produces 61 numeric features + Attack_type label column.
Classes: Normal + 5 attack types (DDoS, MITM, Recon, Injection, Malware).
Each class has distinct mean/cov so PCA + classifier can separate.
"""
import argparse
import os

import numpy as np
import pandas as pd

CLASSES = ["Normal", "DDoS", "MITM", "Recon", "Injection", "Malware"]
N_FEATURES = 61
DEFAULT_PER_CLASS = {
    "Normal": 4000,
    "DDoS": 1500,
    "MITM": 1000,
    "Recon": 1200,
    "Injection": 1100,
    "Malware": 1200,
}


def _class_distribution(name, n, rng):
    base = rng.standard_normal(N_FEATURES)
    seed_map = {c: i for i, c in enumerate(CLASSES)}
    shift = (seed_map[name] + 1) * 1.3
    mean = base + shift * rng.standard_normal(N_FEATURES) * 0.5
    scale = rng.uniform(0.5, 1.5, size=N_FEATURES)
    if name == "Normal":
        scale *= 0.7
    return rng.normal(loc=mean, scale=scale, size=(n, N_FEATURES))


def generate(out_path, per_class=None, seed=42):
    rng = np.random.default_rng(seed)
    per_class = per_class or DEFAULT_PER_CLASS
    frames = []
    for cls in CLASSES:
        n = per_class[cls]
        X = _class_distribution(cls, n, rng)
        df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(N_FEATURES)])
        df["Attack_type"] = cls
        frames.append(df)
    full = pd.concat(frames, ignore_index=True)
    full = full.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    full.to_csv(out_path, index=False)
    print(f"Wrote {len(full)} rows -> {out_path}")
    print(full["Attack_type"].value_counts().to_string())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic/iiot_synthetic.csv")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    generate(args.out, seed=args.seed)


if __name__ == "__main__":
    main()
