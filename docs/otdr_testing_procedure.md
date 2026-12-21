# OTDR Testing Procedure

## OTDR Basics

An Optical Time Domain Reflectometer (OTDR) sends light pulses down a fiber and measures the backscattered light returning from events (splices, connectors, bends, breaks) along the fiber.

## Key Parameters

| Parameter | Definition | Typical Setting |
|-----------|------------|-----------------|
| Pulse width | Width of the light pulse | 5–100 ns (shorter = better resolution, shorter range) |
| Wavelength | Test wavelength | 1310 nm, 1550 nm, or 1625 nm |
| Averaging time | Number of traces averaged | 15–180 seconds |
| Range | Maximum distance displayed | 2× the fiber length |

## Interpreting OTDR Traces

- **Fiber attenuation**: Downward slope of the trace between events
- **Splice**: Non-reflective drop in backscatter level
- **Connector**: Reflective spike followed by a drop
- **Fiber break**: Sharp drop to noise floor with no return
- **Gainer**: Apparent gain at a splice (artifact from backscatter change, not real gain)

## Bidirectional Testing

Always test from both ends to:
1. Average splice losses (true loss = (A→B + B→A) ÷ 2)
2. Locate breaks near the far end
3. Detect gainers and ghost reflections

## Report Contents

- Fiber ID, length, wavelength
- Total loss, splice losses, connector losses
- Event table with distance and loss for each event
- Trace plots from both directions
