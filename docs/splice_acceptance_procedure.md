# Splice Acceptance Procedure — Fusion Splicing

## Acceptance Criteria

| Parameter | Acceptance Limit | Rejection Limit |
|-----------|-----------------|-----------------|
| Fusion splice loss (single-mode) | ≤ 0.10 dB | > 0.15 dB |
| Fusion splice loss (multimode) | ≤ 0.20 dB | > 0.30 dB |
| Splice image: core alignment | Centered, no offset | Visible offset or gap |
| Splice image: core shape | Circular, clean | Bubbles, dust, contamination |

## Test Method

1. Perform fusion splice using approved splicer program for fiber type
2. Read splice loss from splicer display (average of both directions)
3. If loss exceeds acceptance limit, re-splice
4. Record splice ID, fiber type, loss value, and technician ID

## Bidirectional OTDR Verification

For critical splices, verify from both ends:
- True splice loss = (loss from end A + loss from end B) ÷ 2
- Large directional difference (> 0.05 dB) indicates mode field diameter mismatch

## Documentation

Record all splices in the splice log with:
- Splice ID and location
- Fiber type (G.652, G.657, etc.)
- Measured loss (dB)
- Technician name and date
- Splicer model and program used
