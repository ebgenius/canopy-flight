# 002 · Freeze navigation and adapt the motor commands

Accepted on 2026-12-21.

Changing the carried mechanism changes forces and moments even on the same route. Keep the pretrained vision planner fixed, track its reference with a geometric attitude controller and learn an additive correction before allocating motor thrust. This isolates payload effects and works on CPU.

## Training semantics

1. Fly a calibration seed with the new mechanism and the original controller. Record collective thrust T and measured slide displacement q at 100 Hz. A partial flight can supply calibration loads even if it misses a gate.
2. In a separate MuJoCo data instance, sample those configurations upright, at rest, with vertical acceleration T / 0.8 − 9.81. Ask inverse dynamics for required vertical force and body torque. Subtract the nominal collective wrench.
3. Fit a two-feature linear head by least squares with inputs [T, Tq] and four wrench outputs. This estimates the added weight and moving pitch moment. The model uses privileged physics labels during fitting. Reject rank-deficient datasets and mismatched payload masses.
4. Save the numeric coefficients, mass and format version. Evaluate on separate seeds. Report completion and tracking error together. A controller can follow a poor reference very accurately.

This is supervised residual adaptation with a frozen planner. No neural weights are fine-tuned. The two features assume a single fore-aft slide. They omit fast internal accelerations, flex and aerodynamic loads. For a different mechanism, change the feature basis and teacher together, bump the adapter format and test on unseen joint motions.

## Next experiments

Use Gymnasium to train a bounded motor residual on top of the fitted controller. Start with zero actions and compare against that exact baseline. Randomize mass, offsets, servo phase, motor lag and sensor delay separately before combining them. Validate on unseen geometry and keep termination causes. Consider unfreezing the visual head only after separating planner error from control error.
