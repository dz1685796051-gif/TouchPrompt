# Real-sensor preparation protocol (Sprint 06, unconfirmed items only)

Parent: `beafb8f3`. This file is a preparation protocol, not a calibration result. No hardware was
available for this sprint; no synthetic noise, no synthetic calibration values, no human-contact
recordings and no new real measurement data were generated. Every item below is explicitly
**pending** and must be filled from an authorised hardware session before any RA-L claim.

## 1. Frozen physical interface

The 10-D native event remains
`[origin(3), unit direction(3), max stroke, observed projected centre travel, hit, valid]`.
The finite probe is a capsule of radius 0.012 m and half-axis 0.010 m; the derived forward-cap
offset is `(radius + half_axis) = 0.022 m`. A centre-travel interval and its inflated
uncertainty, not a skin XYZ, is the real-measurable quantity. GT surface witness points remain
simulation truth / labelled Oracle inputs.

## 2. Pending hardware items

| Item | Status | Required content before acceptance |
| --- | --- | --- |
| Right F0 taxel count and layout | pending | per-taxel id, patch centroid and normal in the hand frame; no assumed count |
| Taxel baseline and trigger | pending | resting baseline, threshold, hysteresis, debounce and binary trigger polarity |
| Wrist wrench / force-torque channel | pending | channel list, sign convention, bias and saturation; optional until confirmed |
| Encoder timestamps | pending | clock source, sampling rate, jitter bound and interpolation rule for the negative-to-positive trigger pair |
| Patch-to-FK transform | pending | rigid transform from taxel patch frame to the FK end-effector frame, with residual bound |
| Hand-eye calibration | pending | robot-base-from-camera transform, residual bound and repeatability across sessions |
| Probe-to-end-effector offset | pending | capsule centre and axial direction in the end-effector frame |
| Human-contact data | pending | none collected; no human contact is implied by this sprint |

## 3. Required verification sequence (future, still unrun)

1. Record static baselines and trigger thresholds with the probe in free space; establish the
   noise floor without injecting synthetic noise.
2. Repeatedly command known free-space strokes; confirm `hit=0`, `valid=1`, and that the
   complete-miss free-space constraint is consistent with the commanded stroke.
3. Touch a certified rigid gauge with known position, not a human; compare the encoder-FK
   centre interval to the gauge interval under the frozen estimator
   (monotone forward samples, `lo>=0`, `hi<=max_stroke`, width <= 6 mm, transverse <= 5 mm).
4. Record hand-eye and patch-to-FK residuals; freeze both transforms and their uncertainty
   before any deployment-form geometric bridge is evaluated.
5. Only then compare a labelled interval bridge with an equal-information geometric interval
   method. Do not feed GT skin points or Oracle witness ranges to the network or to selection.

## 4. Stop rules

- Any trigger without a monotone encoder-FK pair invalidates the event (`valid=0`).
- Any interval wider than 6 mm, transverse bound above 5 mm, or non-target collision guard
  invalidates the event and forces the frozen G1 fallback.
- No-contact, invalid and low-reliability conditions must not change body parameters.
- Calibration residuals must be reported; missing calibration cannot be replaced by simulation.
