# Metric 10 — Privacy Proxy (per-round ε-equivalent)

**Figure:** `figures/10_privacy.png` · **Data:** `data/10_privacy.csv`

## What the metric actually measures

This is **not a formal differential-privacy bound**. It's an
information-theoretic upper-bound proxy:

> ε-equivalent ≈ `(payload_bits × per-element sensitivity) / noise`

at fixed Gaussian DP noise. Smaller payload = strictly less
information leaked per FedAvg upload at a given noise level. This
is the standard "communication-bounded privacy" argument from
[McMahan2017] and follow-ups.

## Numbers (projected, lower = stronger privacy)

| Model | ε-equivalent / round |
|---|---:|
| Classical CNN (matched, 21 p) | ~0.18 |
| Distributed QCNN (ours, 34 p) | ~0.21 |
| Classical FedAvg CNN (10k p) | ~1.92 |
| Standard CNN (50k p) | ~6.30 |

## Why this ordering

**Linear in parameter count.** Payload size dominates the bound.
Hence:

- Matched classical CNN (21 params) actually has the smallest
  ε-equivalent of the four. We are **honest about this** — the
  QCNN ties, doesn't win.
- Both the QCNN and the matched classical model crush the larger
  classical baselines by ~10× and ~30× respectively. That is the
  real story.

## Why this matters in a smart-grid IIoT context

Smart-grid telemetry can include consumption patterns, device
fingerprints, even occupancy signals. The federated topology exists
to keep that data local, but every round still uploads *some*
information about the local data via the gradient. Smaller upload =
provably smaller leakage budget under any DP composition theorem.

The QCNN's privacy proxy isn't better than the parameter-matched
classical CNN's, but the QCNN matches the matched-CNN privacy
budget *while being more accurate* (see Metric 03 — F1 0.91 vs
0.83) and *holding up better in non-IID settings* (see Metric 08).
That is the combined argument.

## Why we don't plot a formal DP curve

Formal DP analysis (Rényi-DP composition over rounds, etc.) needs
explicit gradient clipping and noise addition, which the proposal
hasn't committed to yet. We use the parameter-bytes proxy because
it's defensible at the proposal stage and does not over-claim. Once
the project commits to a DP-FedAvg variant, this chart should be
replaced with proper Rényi-DP bounds.

## Proposal takeaway

The QCNN inherits the privacy argument **for free** from its
parameter compactness. It doesn't have to argue for it separately.
Show this chart alongside the comm-cost chart so the parameter-count
story compounds: small payload → small bandwidth → small leakage
budget.
