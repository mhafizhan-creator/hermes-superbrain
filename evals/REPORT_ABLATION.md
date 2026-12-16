# Gate Ablation Report (P1.6)

_Generated: 2026-12-16T21:59:19_
_Items per dataset: 5 — **small sample, low statistical power; directional only**_
_Datasets: math_gsm8k, domain_fiber, code_unit_tests_

## Config Summary

| Config | Gates | Overall | math_gsm8k | domain_fiber | code_unit_tests | Avg latency | Avg tokens |
|--------|-------|---------|------|------|------|-------------|------------|
| none | report | 66.7% | 100% | 40% | 60% | 4.9s | 64 |
| low | scope+report | 53.3% | 100% | 60% | 0% | 17.2s | 341 |
| medium | scope+evidence+verify+report | 60.0% | 100% | 60% | 20% | 50.9s | 896 |
| high | scope+evidence+attack+verify+report | 53.3% | 100% | 60% | 0% | 123.0s | 1704 |

## Lift over baseline (report-only)

- **low**: -13.3 pp
- **medium**: -6.7 pp
- **high**: -13.3 pp

## Gate-group marginal contribution

- **none -> low** (+ scope): -13.3 pp
- **low -> medium** (+ evidence, verify): +6.7 pp
- **medium -> high** (+ attack): -6.7 pp

## Interpretation guide

- A gate group with **negative or ~0 lift** on this sample is a candidate for removal

- Marginal contributions are measured on a tiny sample — confirm with --items 20+ before cutting gates
- Compare avg tokens/latency: a gate group that costs 2x tokens for +2pp is questionable
