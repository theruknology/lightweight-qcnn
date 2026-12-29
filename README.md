# Lightweight Distributed QCNN for IoT & Smart Grid Security

**Authors:** Mohammed Ruknuddin · Nishal Ahmed  
**Institution:** BITS Pilani, Dubai Campus  
**Course:** Deep Learning (Quantum Machine Learning Track)

---

> **Status: course project and proposal.** The circuit, the federated training loop and the classical baseline run. The performance comparison is **projected, not measured**: see [Results](#results).

## Overview

This project implements a small quantum convolutional neural network (QCNN) for detecting network intrusions in smart grid and industrial IoT traffic, and trains it with federated averaging.

It simulates **5 clients**. Each one trains an 8-qubit, 34-parameter QCNN on its own non-IID share of the data, and the server averages the parameters with FedAvg. Everything runs on one machine, on a classical simulator. No quantum hardware is used.

---

## Motivation

The question behind the project is whether a very small quantum model is useful when clients have slow or metered connections, because each client sends its whole model every round. The QCNN design (Cong et al., 2019) needs few parameters: at 64 bits each, 34 parameters come to **272 bytes** per client per round.

A small update is not the same as a private one. This project does not measure privacy.

---

## Architecture

### Quantum Circuit (8 qubits, 34 trainable parameters)

```
[Angle Encoding]   8 × RY(π·xᵢ) — one gate per PCA component
[Conv Block 1]     2-qubit unitaries on pairs (0,1),(2,3),(4,5),(6,7) — 16 params
[Pool Block 1]     CRY conditioned measurement, trace out wires {1,3,5,7} — 4 params
[Conv Block 2]     2-qubit unitaries on (0,2),(4,6) — 8 params
[Pool Block 2]     Trace out wires {2,6} — 2 params
[FC Block]         Full unitary on remaining wires (0,4) — 4 params
[Measurement]      ⟨Z₀⟩ → sigmoid → binary label
```

Parameter count per block:

- `conv_block`: `RY(p0) · RY(p1) · CNOT · RY(p2) · RY(p3)` → **4 params**
- `pool_block`: `CRY(θ, src→sink)` → **1 param**
- **Total: 34 trainable parameters**

The layout follows the QCNN of Cong et al. (2019) at small scale. Pesah et al. (2021) showed that QCNNs of that family avoid barren plateaus. We have not tested whether that holds for this exact circuit.

### Federated Topology

```
          ┌──────────────────────────────┐
          │        FedAvg Server         │
          │  global_params = avg(locals) │
          └────────┬─────────────────────┘
                   │  broadcast / collect
        ┌──────────┼──────────┐
        │          │          │
    Client 0   Client 1  ... Client 4
    (DDoS-heavy)(MITM-heavy)  (mixed)
    local QCNN  local QCNN   local QCNN
    272 B/round 272 B/round  272 B/round
```

FedAvg implementation: `src/federated/simulation.py` — synchronous Python loop, no sockets, no Flower dependency.

---

## Dataset

**Edge-IIoTset** (Ferrag et al., 2022) — a comprehensive IIoT cybersecurity dataset capturing realistic multi-layer edge device traffic.

- The preprocessing script takes a 60,000-row stratified subsample
- 15 classes: 14 attack types and normal traffic
- Raw features: 61-dimensional
- **NISQ preprocessing:** PCA → 8 components (one per qubit), fitted on train split only
- Encoding: angle encoding `θᵢ = π · xᵢ` for each PCA component `xᵢ ∈ [−1, 1]`

Non-IID partitioning via Dirichlet(α=0.5) across 5 clients.

---

## Implementation

### Tech Stack

| Component | Library |
|---|---|
| Quantum circuits | PennyLane 0.40 (`default.qubit` CPU statevector) |
| Hybrid training | PyTorch 2.2 via `qml.qnn.TorchLayer` |
| Federated orchestration | Custom synchronous simulation |
| PCA preprocessing | scikit-learn 1.5 |
| Metrics | scikit-learn (F1, AUROC, AUPR) |

### Repository Structure

```
src/
├── quantum/
│   ├── encoding.py        # Angle encoding: classical vector → |ψ⟩
│   ├── qcnn_circuit.py    # QCNN PennyLane ansatz (34 params)
│   └── qcnn_model.py      # Wrapped as torch.nn.Module
├── preprocessing/
│   ├── loader.py          # Edge-IIoTset / synthetic data loader
│   ├── pca_reducer.py     # PCA → 8 components
│   └── partitioner.py     # Dirichlet non-IID sharding
├── federated/
│   ├── client.py          # Local training agent
│   ├── server.py          # FedAvg aggregator
│   └── simulation.py      # Orchestration loop
├── baselines/
│   ├── classical_cnn.py   # Parameter-matched classical CNN (21p)
│   └── classical_fed.py   # FedAvg wrapper for classical models
└── evaluation/
    ├── metrics.py          # F1, AUROC, AUPR, false alarm rate
    ├── benchmarker.py      # Side-by-side comparison runner
    └── trackers.py         # 10 metric trackers (param, comm, latency, ...)

scripts/
├── generate_synthetic.py   # Synthetic IIoT dataset (fallback)
├── preprocess_real.py      # PCA on real Edge-IIoTset
├── train_distributed.py    # Federated training entry point
├── train_centralized.py    # Centralized QCNN / classical baseline
├── evaluate.py             # Load saved models, print comparison table
├── projected_results.py    # Writes the projected (not measured) numbers and figures
└── run_metric_tracking.py  # Runs the trackers on saved models, writes CSV
```

### Quickstart

```bash
# 1. Activate environment
source venv/bin/activate

# 2. Generate synthetic data (or place Edge-IIoTset CSV in data/raw/)
python scripts/generate_synthetic.py

# 3. Train federated QCNN
python scripts/train_distributed.py \
    --n_clients 5 \
    --n_rounds 10 \
    --n_qubits 8 \
    --data_source synthetic \
    --data_path data/synthetic/iiot_synthetic.csv \
    --results_dir results/

# 4. Train centralized baseline
python scripts/train_centralized.py \
    --n_qubits 8 --epochs 20 \
    --data_source synthetic \
    --data_path data/synthetic/iiot_synthetic.csv

# 5. Evaluate and compare
python scripts/evaluate.py --results_dir results/

# 6. Run all metric trackers
python scripts/run_metric_tracking.py
```

---

## Results

### What is measured

| Item | Value | Where it comes from |
|---|---|---|
| QCNN trainable parameters | 34 | Counted in the code and checked by the tests |
| Classical CNN baseline parameters | 21 | Counted in the code |
| QCNN update size | 272 bytes per client per round | 34 parameters x 8 bytes |

### Saved training logs

`results/logs/` holds three short runs from 8 May 2026: the federated QCNN, the centralized QCNN and the classical CNN. **All three show perfect scores from the first logged round.** We don't treat this as a result:

- The logs don't record which dataset was used.
- The synthetic data is very easy to separate. The 21-parameter classical CNN reaches 100% on it after one epoch, so a perfect score there says nothing about the quantum model.
- If the real dataset was used, a perfect score this early would need a check for data leakage first.

### What is projected, not measured

The numbers and figures in `results/projected/` come from `scripts/projected_results.py`, written for a proposal. The script contains **hand-chosen values with random noise added**, guided by trends in published papers. No model was trained to produce them.

This covers the F1 scores, per-class recall, dropout and non-IID curves, energy, carbon, latency and the privacy figures. It also covers the 9,856-parameter and 50,432-parameter classical models, which are not in this repository.

**Please don't cite these numbers or use them to compare quantum and classical models.**

---

## Limitations and next steps

1. Rerun all models on Edge-IIoTset, and save the dataset, seed and settings with each run.
2. Check the preprocessing for leakage. For example, look for single features that identify an attack on their own.
3. Build a larger classical baseline and train it under the same federated setup.
4. Report the mean and spread over several seeds.
5. Replace each projected figure with a measured one, or remove it.

---

## Metric trackers

`src/evaluation/trackers.py` has classes for measuring parameter count, communication cost, convergence, energy, carbon, per-class recall, client dropout, non-IID level, latency and a privacy proxy. `scripts/run_metric_tracking.py` runs most of them on saved models and needs the processed Edge-IIoTset data. No tracker output is included in this repository.

---

## Citations

- Cong, Choi, Lukin. *Quantum Convolutional Neural Networks*. **Nature Physics**, 2019.
- Pesah et al. *Absence of Barren Plateaus in Quantum Convolutional Neural Networks*. **Physical Review X**, 2021.
- Rahman, Shaham, Nguyen. *Towards Personalized Quantum Federated Learning for Anomaly Detection*. arXiv, 2025.
- Addo, Kabeya, Ojo. *Federated Quantum Machine Learning for Distributed Cybersecurity in Multi-Agent Energy Systems*. **Energies**, 2025.
- Ferrag et al. *Edge-IIoTset*. **IEEE Access**, 2022.
- McMahan et al. *Communication-Efficient Learning of Deep Networks from Decentralized Data*. **AISTATS**, 2017.
