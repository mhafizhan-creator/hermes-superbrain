# Fiber Link Budget Calculation Worksheet

## Link Budget Formula

Total Loss = Fiber Attenuation + Splice Loss + Connector Loss + Splitter Loss + Safety Margin

Where:
- Fiber Attenuation = Length (km) × Attenuation Coefficient (dB/km)
- Splice Loss = Number of Splices × Loss per Splice (dB)
- Connector Loss = Number of Connectors × Loss per Connector (dB)
- Splitter Loss = 10 × log₁₀(Split Ratio) + Excess Loss (dB)
- Safety Margin = Typically 3.0 dB

## Example Calculation — 12 km FTTH Link at 1550 nm

| Component | Calculation | Loss (dB) |
|-----------|-------------|-----------|
| Fiber attenuation | 12 km × 0.25 dB/km | 3.00 |
| Splices | 6 × 0.10 dB | 0.60 |
| Connectors | 2 × 0.40 dB | 0.80 |
| Splitter (1:32) | 10 × log₁₀(32) + 0.3 | 15.35 |
| Safety margin | — | 3.00 |
| **Total** | | **22.75 dB** |

## Power Budget Check

Link is feasible if: Tx Power − Rx Sensitivity ≥ Total Loss

Example: Tx = 3 dBm, Rx = −27 dBm → Power Budget = 30 dB ≥ 22.75 dB ✓

## Margin

Margin = Power Budget − Total Loss = 30 − 22.75 = 7.25 dB
