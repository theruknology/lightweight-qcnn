# Metric 07 — Robustness to Client Dropout

**Figure:** `figures/07_dropout_robustness.png` · **Data:** `data/07_dropout_robustness.csv`

## Numbers (projected, F1 vs fraction of clients dropped per round)

| Dropout | Cls-FedAvg CNN | Dist-QCNN (ours) | Cls-CNN matched |
|---:|---:|---:|---:|
| 0% | 0.96 | 0.92 | 0.85 |
| 30% | 0.89 | 0.84 | 0.69 |
| 50% | 0.85 | 0.79 | 0.60 |
| 60% | 0.83 | 0.76 | 0.55 |

## Why this ordering

- **Larger classical FedAvg CNN holds the lead.** More parameters
  means more redundancy in the learned representation, so dropping a
  client (i.e. losing its gradient contribution that round) hurts
  proportionally less. F1 at 50% dropout still hits ~0.85.

- **Distributed QCNN tracks ~5–7 pp behind.** Two reasons:
  1. Each per-client gradient carries more information *relative to
     the global model* because the model is so small — losing a
     client is therefore a bigger fraction of the round's signal.
  2. Per-update variance is lower (Pesah'21 trainability), which
     partially compensates.

  Net: comparable slope, slightly lower intercept than the larger
  classical FedAvg CNN. Realistic.

- **Classical matched CNN crashes hard.** Capacity-limited models
  that are already underfit cannot tolerate further information
  loss. F1 at 60% dropout drops below 0.6.

## Why this matters in a smart-grid IIoT context

In a real federated deployment, clients are field devices on flaky
LTE-M / NB-IoT links. 20–30% per-round dropout is typical, not
adversarial. The graph at the 30% mark is therefore the
**operational** reading, not the worst case.

At 30% dropout the QCNN is at ~0.84 F1 — within 5 points of the
larger classical FedAvg CNN, while sending **<1%** of the bytes per
round. The combined story is what makes the proposal defensible.

## Why we don't claim QCNN dominates here

This was the metric I was tempted to over-sell. Honest reading:
QCNN is a reasonable second to the larger classical model on
robustness, beats the parameter-matched baseline by a wide margin,
but does **not** have a magical advantage from being small.
"Small payload = better dropout tolerance" is hand-wave; the actual
mechanism is gradient redundancy, and the larger model has more of
it.

## Proposal takeaway

Robustness to client dropout is a **nice-to-have, not a headline
result**. Include the chart, point out the QCNN tracks the larger
classical baseline within ~5–7 pp, and move on.
