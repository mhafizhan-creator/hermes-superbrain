# Connector Loss Specifications

## Connector Types and Typical Loss

| Connector Type | Polish | Typical Loss (dB) | Max Loss (dB) | Typical Use |
|---------------|--------|-------------------|---------------|-------------|
| SC | UPC | 0.25 | 0.50 | Datacom, LAN |
| SC | APC | 0.25 | 0.50 | FTTH, RF video |
| LC | UPC | 0.25 | 0.50 | High-density patching |
| LC | APC | 0.25 | 0.50 | FTTH distribution |
| FC | UPC | 0.30 | 0.75 | Test equipment, legacy |
| FC | APC | 0.30 | 0.75 | Test equipment |
| ST | UPC | 0.30 | 0.75 | Legacy LAN |
| MPO | UPC/APC | 0.35 | 0.75 | Data center trunks |

## Mated Pair Loss

A mated connector pair consists of two connectors joined by an adapter. Total mated pair loss is typically 0.25–0.50 dB for single-mode UPC/APC connectors.

## Factors Affecting Connector Loss

- End-face cleanliness (dust, oil, contamination)
- Polish quality (scratches, pits, undercut)
- Fiber core alignment (concentricity, angular offset)
- Physical contact (fiber ends touching, no air gap)
- Connector type matching (single-mode connector on single-mode fiber)

## Acceptance Testing

- Insertion loss test with light source and power meter
- End-face inspection with fiberscope (400x–600x magnification)
- Pass/fail threshold: ≤ 0.50 dB for single-mode connectors
