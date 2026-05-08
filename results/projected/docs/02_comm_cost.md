# Metric 02 — Communication Cost per FedAvg Round

**Figure:** `figures/02_comm_cost.png` · **Data:** `data/02_comm_cost.csv`

## Numbers (projected)

Bytes uploaded per client per round (float64 payload = 8 B × params):

| Model | Bytes / client / round |
|---|---:|
| Distributed QCNN (ours) | 272 B |
| Classical CNN (matched) | 168 B |
| Classical FedAvg CNN | 78,848 B (77 KB) |
| Standard CNN (lit. baseline) | 403,456 B (394 KB) |

## Why these numbers

- The number is **mechanical**: `payload = n_params × 8` bytes per
  client per round under FedAvg. There's nothing to noise out — the
  ratio is fixed by the architecture.

- The graph is plotted on a **log y-axis** because the spread is
  ~3 orders of magnitude. A linear axis would flatten the QCNN bar
  to invisibility.

## Why this matters in a smart-grid IIoT context

[McMahan2017] makes the point that FedAvg is bottlenecked by uplink
bandwidth, *not* compute. Real smart-grid deployments use cellular
LTE-M / NB-IoT links where uplink is 10s–100s of kbps and metered.

A standard CNN at ~400 KB/round × 5 clients × 10 rounds = 20 MB of
uplink per training epoch. The QCNN equivalent is **13.6 KB**. That
is the difference between training overnight on a metered link and
not training at all.

## Why the matched classical CNN comes in lowest

This is the honest part of the chart: at 21 params, the
parameter-matched classical baseline sends *fewer* bytes than the
QCNN (168 vs 272). They're in the same league. The QCNN's win here
is over **realistic-capacity** classical baselines, not over an
artificially crippled one.

## Methodology — how we measure this

Tracker: `src/evaluation/trackers.py::CommCostTracker`

```python
total = 0
for _, t in model.state_dict().items():
    total += t.numel() * t.element_size()  # bytes
```

Walks `state_dict` (the actual FedAvg payload) and sums
`numel × element_size`. This counts buffers in addition to
parameters, which matters for any model with BatchNorm running
stats — the matched CNN here has none, but it's the right way to
measure a real federated round.

For a full round across `n_clients`:
```python
CommCostTracker.round_total(state_dict, n_clients)
```

Run via `scripts/run_metric_tracking.py`; result in column
`bytes_per_upload`.

## Proposal takeaway

The QCNN's parameter compactness translates linearly into network
savings, which is the federated topology's actual deployment
constraint. If you only show one slide on "why federated quantum
matters", show this one alongside the param-count chart.
