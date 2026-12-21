# Wavelength Division Multiplexing (WDM) Overview

## Types

| Type | Channels | Spacing | Application |
|------|----------|---------|-------------|
| CWDM | 2–18 | 20 nm | Metro, access, FTTH |
| DWDM | 40–96+ | 0.4–1.6 nm | Long-haul, backbone |

## CWDM Channels (ITU-T G.694.2)

1271, 1291, 1311, 1331, 1351, 1371, 1391, 1411, 1431, 1451, 1471, 1491, 1511, 1531, 1551, 1571, 1591, 1611 nm

## DWDM Grid (ITU-T G.694.1)

100 GHz grid: 193.10, 193.20, 193.30 … THz (≈1550 nm band)
50 GHz grid: finer spacing for more channels

## Passive CWDM in FTTH

- RF video on 1550 nm, data on 1310/1490 nm, upstream on 1310 nm
- Passive CWDM mux/demux at the central office and subscriber
- No powered equipment in the distribution network
- Enables triple-play (video, voice, data) over a single fiber

## Loss Budget Considerations

- CWDM/DWDM mux/demux insertion loss: 1.5–3.5 dB per unit
- Include mux/demux loss in the link budget
- Channel spacing must match between mux and demux
