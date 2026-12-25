# Method, defaults and limits

[Overview](../README.md) · [Hardware and schema](adapters.md) · [中文](zh.md)

## Free-motion learning

For each joint, use position in radians, velocity in rad/s and commanded position minus measured position. Torque or current is the supervised target at the last frame. It never enters the predictor. Learn this relationship only on trajectories with no external contact, using a consistent load and servo mode.

The default implements the [NEXT architecture and training choices](https://arxiv.org/abs/2606.12406) from Appendix A.1 and the 50-frame history from the ablation study. Each window starts with fresh hidden state. A two-layer unidirectional LSTM (width 128) feeds a two-linear-layer MLP (hidden width 256, ReLU). Dropout is 0.1. Optimize standardized MSE using AdamW, learning rate 0.001, weight decay 0.000001, gradient norm limit 1. Select the lowest validation MSE, with patience 20, warmup 10 and improvement tolerance 0.00001. Our implementation caps training at 200 epochs with batch size 2048. Reduce the batch size on small devices. The quick demo uses width 24, six epochs and batches of 128.

Training statistics count all valid overlapping input windows, and each target once per window endpoint. There is no cross-episode context. A timing interval outside 0.5–1.5 sample periods starts a new segment. Nonmonotonic timestamps are rejected. At 100 Hz, the first 49 frames of each segment carry no prediction. A silent stream emits nothing. Consumers must check freshness independently.

## Case studies behind the presets

Earlier experimental branches motivated these options. Only the code and synthetic examples are distributed here. The original trials, checkpoints, camera feeds and machine configurations remain private. Retrain using this package's checkpoint format.

| Preset | Target | Direction | Omit absolute J5 | Minimum angle standard deviation |
| --- | --- | --- | --- | --- |
| next, piper-v4, aubo-v1 | torque | no | no | numerical epsilon |
| aubo-v2 | torque | yes | no | numerical epsilon |
| aubo-v3 | current | no | no | numerical epsilon |
| aubo-v4 | torque | yes | yes | numerical epsilon |
| aubo-v5 | current | no | yes | numerical epsilon |
| aubo-v6 | torque | yes | no | 1 degree |

With fixed tool inclination during AUBO teleoperation, J5 varied very little. Standardizing by a tiny training deviation amplified small offsets on later trajectories. V4 and V5 omit just the absolute fifth angle **after** computing all tracking errors. V6 keeps the angle and limits normalization gain for low-variance position channels. This never changes robot limits. Prefer a new independent test with representative holds and reversals over assuming a validation improvement generalizes. Compare models within each physical unit.

```bash
python examples/compare.py --train train.h5 --val val.h5 --setup c5-a --out runs/comparison
joint-contact replay free-test.h5 --model runs/comparison/aubo-v6.pt --setup c5-a --free
```

The comparison needs both raw torque and current. It selects on validation and never reads the test file. Check static poses, starts, stops and direction reversals separately. A narrow angle range may be appropriate for the intended task. Report the fraction outside each training angle range and revisit the data if the task changes.

## Detection, calibration and phase labels

Let r be the measured vector minus the free-motion prediction in physical units. Score = sum of absolute components of r. The checkpoint stores starting low/high thresholds from the 95th and 99.9th percentiles of validation scores. These are project heuristics. For deployment studies use a separate calibration set, then freeze values with `--thresholds LOW HIGH`. Very short or nearly constant recordings cannot support reliable high quantiles.

The paper's hysteresis turns on at or above high and turns off at or below low. Use `--frames 1` for that rule. Our default requires five consecutive high samples to reduce spurious spikes seen on PiPER. This adds 40 ms from first crossing to confirmation at 100 Hz, before other delays. Very short contacts may be missed. Review raw peaks and estimate end-to-end latency on the target machine.

The trace contains episode and frame indices, nanoseconds, offline phase, sampling weight, online contact flag, score and signed residuals. Contact flags are -1 unknown, 0 inactive, 1 active. Offline phases are -1 unknown, 0 free, 1 pre-contact, 2 contact. Contact takes priority over the preceding one-second interval. No pre-contact label crosses an episode, gap or unknown frame. Only confirmed onsets are used. Rows remain aligned with the recording.

For FIRST use the training demonstrations of the **downstream policy**. Each frame has probability proportional to its phase weight across the concatenated training set. Unknown frames have weight zero. The default 1:2:2 is an example, configurable with `--weights` at export or `weights=` in Python. Resample with replacement. Recompute phases after aligning to any lower-rate policy timestamps. Never preferentially sample contact into the free-motion model. Do not expose future phase labels to a live policy.

## Evaluating a task

1. Separate complete trials by collection session before model fitting, threshold calibration and blind evaluation. The exact-duplicate check cannot catch every overlapping slice. Vary trajectories, pauses and task-relevant loads within each evaluation plan.
2. Time-align independent video or reference labels. Mark contact start, release and uncertain intervals before looking at predictions. Pair each event to at most one reference within a predetermined tolerance. Report event precision, recall, false alarms per valid free-motion minute, median and P95 delay, and unknown coverage. Free-only data cannot establish recall.
3. **Stacking nuts**. Compare loaded hovering with matched approaches. Verify contact, seating and stable placement after release separately. A misaligned rim can yield a large residual. Use independent pose or visual evidence for seating.
4. **Grasping**. Log actual gripper opening and effort separately. Check against empty closure and verify that the object rises with the gripper. Log unexpected table contact separately from grasp success. The two can coexist. Neither the joint with largest residual nor a static force bias localizes contact.
5. Keep these task interpretations as hypotheses until evaluated. A free-motion model alone cannot supply grasp truth or certify a safe workspace. Never manufacture a collision for a label.
