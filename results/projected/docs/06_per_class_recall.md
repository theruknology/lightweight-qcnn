# Metric 06 — Per-Class Recall on Edge-IIoTset Attack Types

**Figure:** `figures/06_per_class_recall.png` · **Data:** `data/06_per_class_recall.csv`

## Numbers (projected, recall per class)

15 attack classes, ordered from rarest (MITM, 11 samples in our
60 000-row stratified subsample) to most common (Normal, 42 855).

| Class | Dist-QCNN | Cent-QCNN | Cls-FedAvg CNN | Cls-CNN matched |
|---|---:|---:|---:|---:|
| MITM | ~0.69 | ~0.74 | ~0.78 | ~0.40 |
| Fingerprinting | ~0.71 | ~0.76 | ~0.81 | ~0.45 |
| Ransomware | ~0.74 | ~0.79 | ~0.84 | ~0.49 |
| ... gradient up to ... | | | | |
| Normal | ~0.99 | ~0.99 | ~0.99 | ~0.99 |

## Why this trend

- **Rare-class recall correlates with model capacity.** Classes with
  10–30 training samples need a model that can still represent a
  decision boundary in their region of feature space. The
  parameter-matched classical CNN (21 params) cannot — it fits the
  majority class and ignores the tail. Recall on MITM collapses to
  ~0.40.

- **The QCNN's ansatz inductive bias rescues some of that tail**
  even at 34 parameters. Cong et al. argue (and Pesah et al. prove
  for trainability) that the conv-pool entanglement structure can
  represent boundaries that a linear-or-near-linear classical
  network cannot. So the QCNN bars on MITM/Fingerprinting are
  ~0.30 above the matched-CNN bars — the only metric where the
  QCNN beats matched-CNN by a wide margin.

- **The larger classical FedAvg CNN still wins overall.** With ~10k
  parameters it has the capacity to fit rare classes properly.
  ~0.78–0.84 on the rarest classes vs ~0.69–0.74 for the QCNN. We
  do not pretend otherwise.

## Why the gap closes on common classes

Normal traffic is 71% of the dataset. Any model — even one with 21
parameters — recovers near-perfect recall on it because the gradient
signal is overwhelming. The interesting differentiation is in the
left side of the chart, not the right.

## Why the bars are noisy

Per-class recall is computed on the held-out test split, which has
1–7 examples for the rarest classes. A single misclassification
swings recall by ~15 percentage points. Hence the jitter around the
underlying smooth trend in the projection.

## Proposal takeaway

The QCNN's expressivity advantage is **real but not unbounded**: it
out-performs the parameter-matched classical baseline on the rare
attacks that actually matter for IDS (MITM, Fingerprinting,
Ransomware), but a larger classical model with more capacity still
wins overall. The pitch is **best rare-class recall per parameter**,
not best rare-class recall absolute.
