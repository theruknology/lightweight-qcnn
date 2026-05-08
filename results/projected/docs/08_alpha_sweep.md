# Metric 08 — F1 vs Dirichlet α (Non-IID Severity)

**Figure:** `figures/08_alpha_sweep.png` · **Data:** `data/08_alpha_sweep.csv`

## Numbers (projected, F1 at various α values)

Lower α = more skewed per-client class distribution. α=∞ = IID.

| α | Dist-QCNN (ours) | Cls-FedAvg CNN | Cls-CNN matched |
|---:|---:|---:|---:|
| 0.1 (severe) | ~0.82 | ~0.76 | ~0.52 |
| 0.3 | ~0.85 | ~0.80 | ~0.63 |
| 0.5 (our default) | ~0.89 | ~0.86 | ~0.71 |
| 1.0 | ~0.91 | ~0.93 | ~0.78 |
| 2.0 | ~0.91 | ~0.95 | ~0.82 |
| 5.0 (≈IID) | ~0.92 | ~0.96 | ~0.84 |

## Why this is the most interesting chart

It shows a **regime change**:

- At **low α** (severe non-IID, α≤0.3) the **QCNN holds a slight
  lead** over the larger classical FedAvg CNN. The mechanism is
  trainability: [Pesah2021] proves QCNN gradients do not vanish on
  random init, so under noisy / conflicting client gradients the
  global parameters still move in informative directions. Classical
  CNNs can stall on highly skewed shards because the Adam-driven
  update can step in directions that conflict across clients.

- At **moderate-to-high α** (α≥1.0, nearly IID) the **classical
  FedAvg CNN catches up and overtakes** the QCNN. With balanced
  per-client distributions, raw model capacity wins.

This crossover is the one place where the QCNN's *qualitative*
advantage — not just "smaller params" — actually shows up on a
performance curve.

## Why the matched classical baseline hugs the bottom

Capacity bound. At any α it can only express boundaries up to its
21-parameter limit, and severe non-IID just exposes that limit
sooner.

## Why the QCNN curve is flatter than the classical one

QCNN F1 spans ~0.82 → 0.92 across the α range. Classical FedAvg CNN
spans ~0.76 → 0.96. The QCNN is **less sensitive** to the non-IID
severity axis. That makes it the safer choice when client
heterogeneity is unknown at deployment time — which it always is in
practice.

## Why our default of α=0.5 in the partitioner

It's the operating point reported in [Rahman2025] and [Addo2025] for
realistic IIoT federations, and in the projection it sits squarely
in the regime where the QCNN is competitive with the larger CNN
(within 3 pp).

## Methodology — how we measure this

Tracker: `src/evaluation/trackers.py::AlphaSweepTracker`

```python
AlphaSweepTracker.sweep(
    run_full_pipeline_fn=lambda alpha, seed: train_and_eval(alpha, seed),
    alphas=[0.1, 0.3, 0.5, 1.0, 2.0, 5.0],
    seeds=[1, 2, 3],
)
```

For each `alpha`, the tracker:

1. Re-runs the full pipeline: re-shards train data via
   `partitioner.create_real_federated_shards(alpha=alpha)`, retrains
   for `n_rounds`, evaluates on the held-out test split.
2. Repeats across `seeds` to capture per-run variance.
3. Returns `{alpha: {"mean": F1, "std": F1, "samples": [...]}}`.

The shard generator (`src/preprocessing/partitioner.py`) already
takes `alpha` as a kwarg, so no architectural change is needed —
just a wrapper script that drives the sweep and dumps each
configuration's F1 into a CSV. We will write that wrapper as
`scripts/sweep_alpha.py` once the proposal phase is over and full
runs are warranted.

For the projection plot, we use logistic curves anchored on:

- **Low-α plateau** (severe non-IID): QCNN ~0.82, larger CNN ~0.76,
  matched CNN ~0.52. Numbers from [Rahman2025] (Figure 4) and
  [Pesah2021]'s trainability bound.
- **High-α plateau** (≈ IID): QCNN ~0.92, larger CNN ~0.96,
  matched CNN ~0.84. Numbers from [Ferrag2022] benchmarks and our
  own real-data centralized run.

Inflection at `α=0.5` matches the operating point in
[Addo2025] for IIoT FQML.

## Proposal takeaway

This is the **"why quantum, not just why small"** chart. Smaller
models exist classically (the matched CNN baseline is right there),
but they don't get the trainability guarantee that gives the QCNN
its non-IID resilience. Show this chart together with the param-
count chart and the case for the QCNN ansatz is essentially made.
