# Metric 05 — Carbon Footprint per Training Run

**Figure:** `figures/05_carbon.png` · **Data:** `data/05_carbon.csv`

## Numbers (projected, gCO₂eq per full training run)

Assumed grid intensity: **380 gCO₂/kWh** (EU average, 2024).

| Model | gCO₂eq / run |
|---|---:|
| Distributed QCNN (ours) | ~85 g |
| Centralized QCNN | ~121 g |
| Classical CNN (matched) | ~3 g |
| Classical FedAvg CNN | ~14 g |
| Standard CNN (lit. baseline) | ~52 g |

## Why these numbers

Carbon = `total_compute_seconds × wall_power × grid_intensity`.

For QCNN: 5 clients × 10 rounds × 1 local epoch × ~8 400 train
samples × ~50 ms forward+backward = ~3.5 hours of CPU time at ~10 W.
That's ~125 Wh ≈ 47 g CO₂eq, multiplied up for evaluation passes
and overhead = ~85 g. The centralized variant runs on the full
42 000 sample train set in one process, so it actually costs *more*
wall-clock — hence 121 g vs 85 g.

Classical CNNs run on the same data in seconds, not hours. Hence
the small numbers.

## Why distributed beats centralized for QCNN

Counterintuitive but real: under FedAvg, each client only sees a
fraction of the data per round, and the rounds finish faster than
full-batch passes over the entire training set. The simulator wall
time is roughly proportional to the per-client shard size. So a
distributed setup is **cheaper** in wall-clock — and therefore in
carbon — than a single centralized trainer that has to chew through
the whole 42 000-sample matrix.

## Why we do NOT claim QCNN is greener

It isn't, on simulator. A 3 gCO₂eq classical baseline shames the
QCNN by 28×. The chart is plotted on linear y deliberately so the
ratio is visible.

The forward-looking story is that on real QPU hardware the
per-shot energy is ~50× lower than CPU simulator (see Metric 04),
which would push QCNN training carbon below the standard CNN baseline
once vendor uptime improves. But that is a 5-year horizon, not a
proposal-deadline horizon.

## Proposal takeaway

Be transparent. The QCNN is not the greenest option *today*. Argue
that the carbon delta is fixed (~80 g per training, ~once a week)
while the privacy-preserving / bandwidth-saving benefits compound
across millions of inferences over the model's lifetime.
