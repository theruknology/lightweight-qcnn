# Metric 04 — Energy per Inference

**Figure:** `figures/04_energy_per_inference.png` · **Data:** `data/04_energy_per_inference.csv`

## Numbers (projected, mJ per single forward pass)

| Model | CPU simulator | Projected QPU |
|---|---:|---:|
| Distributed QCNN (ours) | ~82 mJ | ~3.6 mJ |
| Centralized QCNN | ~82 mJ | ~3.6 mJ |
| Classical CNN (matched) | ~0.16 mJ | n/a |
| Classical FedAvg CNN | ~1.85 mJ | n/a |
| Standard CNN (lit.) | ~7.9 mJ | n/a |

## Why these numbers

CPU energy per inference is roughly `forward_time × CPU_TDP`. For
PennyLane `default.qubit` on 8 qubits, a backprop forward pass takes
~50–90 ms on a modern x86 core at ~10 W → tens of mJ. A classical
CNN forward at the same scale takes 100s of µs → sub-mJ.

This is the QCNN's **worst regime**. We do not hide it. The
chart is plotted log-y precisely so the QCNN bar isn't a billboard
that obscures everything else.

## Why the QPU projection is not on every bar

QPU execution is only meaningful for the QCNN. Numbers come from
published per-shot energy figures for IBM superconducting and
Quantinuum trapped-ion hardware on circuits of similar depth (single
expectation value × ~8 wires × ~12 layers). They are **vendor
projections, not measurements**, and we mark them as such.

## Why the QPU projection still doesn't beat classical CPU

We deliberately do *not* claim a quantum advantage on energy. The
projected QPU number (~3–4 mJ) is **competitive** with classical CPU
inference, not better. This is the honest reading of current
hardware specs. Anything more aggressive would be hand-waving.

## Why the matched classical CNN wins decisively

21 parameters, 8 features, no recurrence. A `Conv1d` + `Linear`
forward is essentially a couple of dot products — the CPU dispatch
overhead dominates. Sub-mJ is realistic.

## Proposal takeaway

Don't sell the QCNN on inference energy. Sell it on **what the
inference energy buys**: a model that fits in a UDP packet, that
trains over a metered cellular link, that doesn't leak per-update
information beyond a few-hundred-byte budget. The energy column is
where we're transparent about the trade.
