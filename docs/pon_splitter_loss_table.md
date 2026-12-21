# PON Splitter Loss Table

## Theoretical Splitter Loss by Split Ratio

| Split Ratio | Theoretical Loss (dB) | Typical Measured Loss (dB) |
|-------------|----------------------|----------------------------|
| 1:2 | 3.0 | 3.5–4.0 |
| 1:4 | 6.0 | 6.5–7.5 |
| 1:8 | 9.0 | 9.5–11.0 |
| 1:16 | 12.0 | 12.5–14.5 |
| 1:32 | 15.1 | 15.5–17.5 |
| 1:64 | 18.1 | 18.5–21.0 |

## Formula

Splitter loss (dB) = 10 × log₁₀(N) + excess_loss

Where:
- N = split ratio (number of outputs)
- excess_loss = 0.2–0.5 dB per split stage (manufacturing imperfections)

## PON Classes

| Class | Downstream Rate | Split Ratio | Reach | Power Budget |
|-------|----------------|-------------|-------|--------------|
| GPON Class B+ | 2.488 Gbps | 1:32 | 20 km | 28 dB |
| GPON Class C+ | 2.488 Gbps | 1:64 | 20 km | 32 dB |
| XGS-PON | 9.953 Gbps | 1:32 | 20 km | 32 dB |

## Notes

- Higher split ratios reduce the reach of the PON
- Splitter loss is passive (no power required)
- Excess loss accumulates with each splitting stage
- In FTTH, splitters are typically located in outdoor closures
