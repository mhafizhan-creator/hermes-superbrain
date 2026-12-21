# Chromatic and Polarization Mode Dispersion

## Chromatic Dispersion (CD)

Different wavelengths of light travel at different speeds in fiber, causing pulse spreading over distance.

| Fiber Type | Zero-Dispersion Wavelength | Dispersion at 1550 nm |
|------------|---------------------------|----------------------|
| G.652.D | ~1310 nm | ~17 ps/(nm·km) |
| G.657.A1/A2 | ~1310 nm | ~17 ps/(nm·km) |

- CD scales linearly with distance and source spectral width
- At 1310 nm (near zero-dispersion for G.652), CD is negligible for short links
- At 1550 nm, CD accumulates ~17 ps per nm per km
- For 10 Gbps systems over 80 km, CD compensation may be needed

## Polarization Mode Dispersion (PMD)

Different polarization states travel at slightly different speeds due to fiber asymmetry.

- PMD increases with the square root of distance (√L)
- Matters most at high bit rates (10 Gbps+) over long distances
- G.652 has low but non-zero PMD
- Fiber stress, temperature changes, and aging increase PMD
- PMD compensation is rarely needed below 40 Gbps

## Mitigation

- Dispersion-compensating fiber (DCF) or electronic dispersion compensation (EDC)
- Use dispersion-shifted fiber (G.655) for long-haul DWDM
- Limit bit rate or distance for uncompensated links
