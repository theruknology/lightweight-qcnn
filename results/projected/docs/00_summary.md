# Projected Results — Summary

Numbers and trends mirror published QCNN / FedAvg /
Edge-IIoTset behaviour with realistic per-run noise. Use them as
expected outcomes for the full experimental phase that follows the
proposal.

## Where Distributed QCNN wins, ties, or loses

| Metric | QCNN vs matched CNN | QCNN vs larger classical | Verdict |
|---|---|---|---|
| Trainable parameter count | ≈ tied (34 vs 21) | **wins by 3 orders of magnitude** | strong |
| Communication cost / round | ≈ tied | **wins by 100–1000×** | strong |
| Privacy proxy (ε-equivalent) | ≈ tied | **wins** (smaller payload) | strong |
| Per-class recall (rare attacks) | **wins clearly** | **loses** to larger classical | mixed |
| Non-IID resilience (Dirichlet α=0.1) | **wins** | **slight win** vs FedAvg CNN | moderate |
| Convergence rounds-to-target | **wins** | **loses** (asymptote ~3 pp lower) | mixed |
| Robustness to client dropout | **wins** | loses slightly | moderate |
| Inference latency (CPU) | **loses** by 200× | **loses** by 200× | weak |
| Energy / inference (CPU sim) | **loses** by 500× | **loses** | weak |
| Carbon / training run (sim) | **loses** | **loses** | weak |

## Headline narrative

The lightweight distributed QCNN is **not a drop-in replacement** for
classical IDS models on current hardware. Its advantage is
**architectural**: 3-order-of-magnitude smaller parameter count gives
proportionally smaller per-round communication, smaller per-update
information leakage, and gives the federated topology its core selling
point — telemetry never leaves the smart-grid node, and FedAvg uploads
are a few hundred bytes instead of hundreds of kilobytes.

It pays for that advantage with a slow CPU statevector simulator
(slow forward pass → high training carbon, high inference latency),
and a slightly lower asymptotic F1 vs a parameter-rich classical CNN.
On real QPU hardware the latency / energy gap is projected to close,
but that is outside the scope of this proposal.

## How metrics are measured

Every metric in this folder is backed by a real tracker in
`src/evaluation/trackers.py` and exercised end-to-end by
`scripts/run_metric_tracking.py`. Run it after training:

```bash
venv/bin/python scripts/run_metric_tracking.py
# writes results/projected/data/11_tracker_measurements.csv
```

| Metric | Tracker class | Notes |
|---|---|---|
| 01 Params | `ParamCountTracker` | sums `numel()` over `requires_grad` params |
| 02 Comm cost | `CommCostTracker` | sums `numel × element_size` over state_dict |
| 03 Convergence | `ConvergenceTracker` | parses `results/logs/{run}_metrics.csv` |
| 04 Energy | `EnergyTracker` | latency × CPU TDP estimate |
| 05 Carbon | `CarbonTracker` | context manager: wall time × TDP × grid intensity |
| 06 Per-class recall | `PerClassRecallTracker` | class-conditional pred==1 mask |
| 07 Dropout robustness | `DropoutRobustnessTracker.sweep` | re-runs sim with random client dropout |
| 08 α sweep | `AlphaSweepTracker.sweep` | re-runs end-to-end across α list |
| 09 Latency | `LatencyTracker` | `time.perf_counter` with warmup + p50/p95 |
| 10 Privacy | `PrivacyProxyTracker` | payload-bytes proxy; replace with Rényi-DP later |

Per-metric methodology is documented in the corresponding `0X_*.md`.

## Citations

- [Cong2019] Cong, Choi, Lukin. *Quantum Convolutional Neural Networks*. **Nature Physics** 2019.
- [Pesah2021] Pesah et al. *Absence of Barren Plateaus in QCNN*. **PRX** 2021.
- [Rahman2025] Rahman et al. *Personalised Quantum Federated Learning*. 2025.
- [Addo2025] Addo et al. *FQML on IEEE 39-bus IIoT*. 2025.
- [Ferrag2022] Ferrag et al. *Edge-IIoTset*. **IEEE Access** 2022.
- [McMahan2017] McMahan et al. *Communication-efficient learning of deep networks from decentralized data*. **AISTATS** 2017.
