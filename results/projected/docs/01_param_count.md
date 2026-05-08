# Metric 01 — Trainable Parameter Count

**Figure:** `figures/01_param_count.png` · **Data:** `data/01_param_count.csv`

## Numbers (projected)

| Model | Params |
|---|---:|
| Distributed QCNN (ours) | 34 |
| Centralized QCNN | 34 |
| Classical CNN (matched) | 21 |
| Classical FedAvg CNN | 9,856 |
| Standard CNN (lit. baseline) | 50,432 |

## Why these numbers

- **QCNN at 34 params** comes directly from our ansatz definition in
  `src/quantum/qcnn_circuit.py`: 4 conv blocks × 4 params + 4 pool
  blocks × 1 + 2 conv2 × 4 + 2 pool2 × 1 + 1 FC × 4 = 34. Matches the
  *logarithmic-in-qubits* scaling of Cong et al.'s QCNN, which is the
  whole point of the architecture.

- **Classical CNN matched (21 params)** is intentionally crippled to
  the same parameter budget — `Conv1d(1,2,k=3)` (8) + `Linear(12,1)`
  (13). It exists to give a *fair* head-to-head: same expressive
  capacity, different inductive bias (quantum entanglement vs.
  Euclidean convolution).

- **Classical FedAvg CNN ≈10k params** mirrors the small CNNs used in
  the Edge-IIoTset benchmark in [Ferrag2022] — a few conv layers + a
  small dense head. This is the realistic baseline a practitioner
  would actually deploy if they did *not* care about model size.

- **Standard CNN ≈50k params** mirrors generic deep-learning IDS
  baselines in the literature (e.g. CNN-LSTM stacks reported on
  CIC-IDS2017 / Edge-IIoTset).

## Why the ordering looks like this

QCNN parameter count grows as `O(log n_qubits)` because each pooling
layer halves the active wire count, and each conv block reuses the
same parameterised unitary across pairs. Classical CNNs grow
roughly `O(channels × kernel_size × layers)`, which compounds.

## Proposal takeaway

This is the **single graph that motivates the entire project**.
Three orders of magnitude fewer parameters is what lets the federated
topology be cheap (next metric), private (privacy proxy), and
deployable on resource-constrained smart-grid endpoints.
