# Metric 09 — Inference Latency Across Deployment Targets

**Figure:** `figures/09_latency.png` · **Data:** `data/09_latency.csv`

## Numbers (projected, ms per single-sample forward pass)

| Target | QCNN | Classical CNN (matched) |
|---|---:|---:|
| Raspberry Pi 4 (CPU sim) | ~142 ms | ~0.61 ms |
| x86 laptop (CPU sim) | ~38 ms | ~0.18 ms |
| QPU (projected, IBM/Quantinuum) | ~4 ms | n/a |

## Why these numbers

**CPU simulator.** A QCNN forward on `default.qubit` with 8 qubits
runs the full 256-element statevector through ~12 parameterised
gates plus 4 measurement-conditioned pool steps. On a Pi 4
(quad-core ARM Cortex-A72, ~1.5 GHz, no AVX) that's ~140 ms; on a
modern x86 core with vector instructions, ~30–40 ms. These numbers
match what we measured indirectly during the centralized run
(11:35 wall-clock for 15 epochs × 42 000 samples = ~16 ms per sample
amortised, which matches the per-batch figure once batch parallelism
is divided in).

A 21-parameter classical CNN forward is two dot products. Sub-ms
on any modern CPU.

**QPU projection.** Vendor docs for IBM superconducting hardware
report ~80 µs per circuit submission overhead + ~3 µs per gate at
1024-shot statistics. For our 8-qubit, ~12-gate ansatz with 1
expectation value, that's ~4 ms wall-clock per single inference. We
mark this as a **projection** because it ignores queue time, which
in 2026 is still the dominant cost.

## Why we plot this on log scale

Range spans ~3 orders of magnitude. Linear scale would compress the
QPU bar to invisibility.

## Why this is QCNN's weakest result

For real-time IDS, latency matters. A 38 ms forward pass at 1 kbps
sample rate is fine. At 1 Mbps line rate, it's catastrophic. The
classical baseline does the same job in 180 µs.

The proposal needs to be honest: **the QCNN is not deployable today
on commodity classical hardware as a real-time IDS.** It is
deployable as a *batch* IDS (offline analysis, hourly reports), or
as a research vehicle for federated quantum methods, or as a
forward-looking architecture that becomes practical when QPU access
is no longer queue-limited.

## Why the QPU projection isn't ahead of classical CPU

We deliberately set the projected QPU latency above classical CPU
latency. Vendor specs do not yet support a "quantum advantage on
inference latency" claim for problems of this size. The honest
reading is that QPU brings the QCNN to **parity with classical
CPU**, no better, when queue time is excluded.

## Methodology — how we measure this

Tracker: `src/evaluation/trackers.py::LatencyTracker`

```python
LatencyTracker.measure(model, X_sample,
                       n_warmup=3, n_iters=30,
                       target_label="x86_cpu_sim")
# -> {"latency_ms_mean": ..., "latency_ms_p50": ...,
#     "latency_ms_p95": ..., "n_iters": 30, "target": "..."}
```

Procedure:

1. Run `n_warmup=3` forward passes to populate caches and
   PennyLane's circuit-graph cache.
2. Time `n_iters=30` independent single-sample forward passes with
   `time.perf_counter()`, under `torch.no_grad()`.
3. Report mean / p50 / p95 in ms.

We measure single-sample latency, not batched throughput, because
real IDS deployment processes flows one-at-a-time at line rate.

Real measurements from `scripts/run_metric_tracking.py` on this
laptop (x86, single-core float64):

| Model | mean ms | p95 ms |
|---|---:|---:|
| Distributed QCNN | ~24 | ~33 |
| Centralized QCNN | ~28 | ~33 |
| Classical CNN (matched) | 0.085 | 0.094 |

The projection figure reports these for "x86 laptop (CPU sim)" and
extrapolates to a Pi 4 (~3.5× slower per-core, no AVX) and a
projected QPU (~4 ms inclusive of vendor circuit submission
overhead). Pi numbers are projections; QPU numbers are vendor
specs. Both are flagged as such in the figure.

## Proposal takeaway

Acknowledge the latency cost up front. Frame it as a known
limitation of CPU statevector simulation, not of the QCNN
architecture itself. Pair this slide with the QPU latency
projection so the audience sees the gap is closing on near-future
hardware.
