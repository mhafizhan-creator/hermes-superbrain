# Return Loss and Reflectance in Fiber Optic Systems

## Definitions

- **Return Loss (ORL)**: Ratio of reflected optical power to incident power, expressed in dB. Higher return loss (e.g., −55 dB) means less reflection.
- **Reflectance**: Same concept as return loss, sometimes expressed as a positive dB number (e.g., 55 dB reflectance = −55 dB return loss).
- **Insertion Loss**: Loss of signal power when light passes through a connection.

## Typical Values

| Component | Typical Return Loss | Application |
|-----------|--------------------|-------------|
| UPC connector | −50 dB | Datacom, LAN |
| APC connector | −65 dB | FTTH, RF video, analog |
| Fusion splice | −40 to −60 dB | Permanent joints |
| Fiber end (flat cleave) | −14 to −16 dB | Unconnectorized fiber |

## Impact on Systems

### Digital Data Links
- Reflections cause jitter and error bursts
- More tolerant of moderate return loss
- Typical requirement: > −30 dB return loss

### Analog CATV / RF-over-Fiber
- Reflections cause beat noise and CNR degradation
- Requires high return loss (APC connectors)
- Typical requirement: > −55 dB return loss

### High-Speed Systems (10 Gbps+)
- Reflections cause inter-symbol interference
- Requires APC connectors and clean end-faces

## Measurement

Measured with an OTDR or optical return loss meter. APC connectors (green housing) are required for high-return-loss applications.
