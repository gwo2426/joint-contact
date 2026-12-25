# Joint Contact

**Detect possible contact from a robot arm’s own joint signals.** Learn the torque or current expected in free motion, subtract it from the measured load, then review unusual residuals before using them to sample demonstrations.

[Real robot results](#real-robot-results) · [Run the demo](#run-it-without-a-robot) · [中文指南与实机结果](docs/zh.md) · [Connect an arm](docs/adapters.md) · [Method](docs/method.md)

![Train on free motion, subtract NEXT's prediction from measured effort, detect candidates, then use reviewed events for FIRST sampling](docs/pipeline.svg)

This independent PyTorch implementation of [FACTR 2](https://arxiv.org/abs/2606.12406) supports variable joint counts. The predictor uses position, velocity and tracking error (target angle minus measured angle). Effort is the training target. Contact candidates come from the sum of absolute joint residuals. FIRST uses reviewed events offline to sample pre-contact and contact frames more often.

## Real robot results

| Platform | What we measured | Key result |
| --- | --- | --- |
| AgileX PiPER | V4 on a separate 300 s free-motion test | **0.0301 N·m** mean absolute error (MAE), **4 false alarms** |
| AUBO C5 | V2 vs V6 on the same 60 s validation run | **2.389 → 0.665 N·m** MAE, a **72.2% reduction** |

These are archived hardware experiments from the development branches that informed the public presets. Both used 100 Hz telemetry and 50-frame windows. They measure **free-motion prediction error**. Contact recall, grasp success and force accuracy during contact remain unmeasured. The data splits and signal sources differ across arms, so compare versions within a platform and target unit.

### PiPER · When does free motion trigger the detector?

We trained V4 on 540 s of a 600 s recording and selected the checkpoint on the final 60 s. With the model and thresholds fixed, we collected a fresh 60 s validation run and a separate 300 s test. We converted the right follower’s motor currents to joint torque estimates. J4 and J5 had the largest test errors.

| V4 recording | Valid windows | Six-joint MAE | False alarms | Active time |
| --- | ---: | ---: | ---: | ---: |
| Fresh validation | 5,844 | 0.0258 N·m | 0 | 0.00 s |
| Independent test | 29,470 | 0.0301 N·m | 4 | 3.71 s |

![PiPER test from 265 to 273 seconds. Signed J4 and J5 residuals and the six-joint detector score show three false alarms.](docs/piper-test.svg)

**Reading the trace.** Orange marks false alarms during free motion. The top panel shows two signed residuals. The lower panel uses all six joints. Five consecutive scores at or above 0.5262 N·m trigger the detector, and a score at or below 0.2808 N·m clears it. The other alarm began at 93.11 s, outside this excerpt.

<details>
<summary>Per-joint errors and the earlier PiPER model comparison</summary>

All values are in N·m. P99 is the 99th percentile of absolute residuals.

| V4 | J1 | J2 | J3 | J4 | J5 | J6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation MAE | 0.0091 | 0.0198 | 0.0101 | 0.0348 | 0.0536 | 0.0273 |
| Test MAE | 0.0094 | 0.0248 | 0.0123 | 0.0448 | 0.0579 | 0.0313 |
| Test P99 | 0.0394 | 0.1000 | 0.0537 | 0.2130 | 0.2440 | 0.1354 |

**Earlier benchmark** · These archived runs each scored 29,837 windows. This benchmark was reused for diagnostics. V4 performed worse on that earlier motion distribution. Its newer 0.0301 N·m result comes from different trajectories and cannot establish an improvement over V2 or V3. V3 was retired after concerns about the training motions.

| Model | MAE | J1 | J2 | J3 | J4 | J5 | J6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V2 | 0.0316 | 0.0104 | 0.0226 | 0.0155 | 0.0470 | 0.0615 | 0.0326 |
| V3 (retired) | 0.0293 | 0.0093 | 0.0209 | 0.0138 | 0.0434 | 0.0570 | 0.0311 |
| V4 | 0.0609 | 0.0144 | 0.0727 | 0.0468 | 0.0728 | 0.1199 | 0.0391 |

Changing the thresholds using the fresh validation run produced 7 false alarms on the new test, up from 4 at the original settings. The figure uses the original settings.

</details>

### AUBO C5 · What changed across six models?

The VR controller held tool inclination nearly constant. J5’s training angle standard deviation was only **0.0305°**, so normalization amplified small offsets. V6 kept the angle and applied a 1° minimum standard deviation to position inputs. Only J5 reached that floor. The physical joint limits were unchanged.

![AUBO six-joint validation MAE. Torque models V1, V2, V4 and V6 are compared in N·m, current models V3 and V5 in A.](docs/aubo-models.svg)

**V6** had the lowest torque MAE. **V5** reduced current MAE by 58.0% relative to V3, but its error increased during the initial stationary hold. For tasks with pauses, check the stationary error separately. The two panels use different units and scales.

<details>
<summary>All six variants, checkpoint selection, stationary hold and earlier test</summary>

All models used 600 s of free motion for training. The same 5,948 validation windows were used for model selection and comparison. The initial hold is a subset of 415 windows at one pose. The final three columns report six-joint MAE in each row’s unit.

| Model | Inputs or change | Unit | Best epoch | Validation | Initial hold | Earlier test |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| V1 | NEXT inputs | N·m | 4 | 2.878 | 1.337 | 4.252 |
| V2 | V1 + velocity signs | N·m | 2 | 2.389 | 1.221 | 3.262 |
| V4 | V2 without absolute J5 angle | N·m | 61 | 0.740 | 2.659 | — |
| V6 | V2 + 1° angle std. floor | N·m | 41 | 0.665 | 0.913 | — |
| V3 | NEXT inputs, current target | A | 9 | 0.225 | 0.212 | 0.424 |
| V5 | V3 without absolute J5 angle | A | 46 | 0.095 | 0.303 | — |

The earlier 300 s test (29,658 scored windows) helped diagnose the J5 shift. Only V1–V3 have archived test results. V4–V6 need a new blind test. The PiPER and AUBO version numbers are independent.

</details>

![AUBO raw J2 torque during a reversal trial, then V2 and V6 J2 absolute prediction errors from a different validation run.](docs/aubo-j2.svg)

**Two recordings.** The upper panel shows unsmoothed J2 torque feedback from a separate direction-change trial. The lower panel compares J2 prediction error on the shared validation run. Each point averages up to 50 consecutive absolute errors. J2 MAE fell from **7.257 to 1.166 N·m**. The headline 72.2% reduction averages all six joints.

[Compare the six presets on your recordings](docs/method.md#case-studies-behind-the-presets) · [Inspect the training script](examples/compare.py)

## Run it without a robot

Use Python 3.10+ with a compatible PyTorch wheel. No ROS, GPU, hardware SDK, dataset or pretrained checkpoint is needed for the demo.

```bash
git clone https://github.com/gwo2426/joint-contact.git
cd joint-contact
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[test]'
joint-contact demo demo
python -m pytest -q
```

Open `demo/mixed.svg` and compare `demo/results.json` with `demo/mixed.csv`. The demo trains a small LSTM and evaluates two copies of a held-out motion. Only one has synthetic torque pulses, at frames 220–284 and 580–644. Inspect both recordings. A high residual can also come from poor motion coverage. Use a fresh output folder each run.

<details>
<summary>View the synthetic example</summary>

![Toy six-axis residuals with two injected pulses on J2 and J5 and orange detection intervals](docs/demo.svg)

*Generated by the CPU demo. Each row has its own scale. The gray region is model warmup. Orange bands are candidate intervals. This example contains no robot measurements.*

</details>

## Train and inspect your own arm

Choose a unique setup ID for each robot, tool, payload, firmware, signal conversion and controller combination. Below, the input files come from three independent free-motion sessions and one labeled demonstration. [Record or convert them first](docs/adapters.md).

```bash
joint-contact check train.h5 --setup arm-a
joint-contact train --setup arm-a --train train.h5 --val val.h5 --model arm.pt
joint-contact replay free-test.h5 --setup arm-a --model arm.pt --free
joint-contact replay task.h5 --setup arm-a --model arm.pt --trace task.csv --plot task.svg
joint-contact stream --setup arm-a --model arm.pt < telemetry.jsonl
```

Use `--free` only for confirmed free motion. The command reports per-joint and overall MAE, P99 absolute residuals, angle coverage and false events per valid minute. Without that flag, the tool reports residual and event statistics without assuming zero external load. A stream returns one JSON line per input frame. Missing history is marked `contact=-1`.

- **PiPER** · `--preset piper-v4` uses baseline NEXT inputs. The passive [SocketCAN example](examples/piper.py) applies firmware-specific current conversion before training.
- **AUBO** · `--preset aubo-v6` adds velocity direction and an angle standard-deviation floor. Compare torque and current variants with [the six-model experiment](examples/compare.py).
- **Another arm** · Use the default `next` preset or customize `--target current`, `--direction`, `--floor-deg 1` and `--omit-angle 5` as appropriate. Collect new free-motion data for that setup. Settings and thresholds do not transfer automatically.

## FIRST for behavior cloning

```python
from joint_contact import sampler
from torch.utils.data import DataLoader

# One array per training demonstration, aligned 1:1 with dataset indices.
def policy_loader(dataset, episode_contacts, hz=100):
    assert len(dataset) == sum(map(len, episode_contacts))
    draws = sampler(episode_contacts, hz=hz, weights=(1, 2, 2))
    return DataLoader(dataset, batch_size=32, sampler=draws)
```

Pass contact flags from reviewed demonstration traces. Use the policy dataset's frame rate after alignment. The sampler prioritizes the second before onset and contact itself. This is an offline training step. Keep validation and test episodes untouched. [See phase semantics and calibration](docs/method.md).

## Scope and attribution

Research telemetry only. The examples issue no motion, torque, gripper or enable commands. Keep independent safety systems active. Never use these scores as protective stops or direct force feedback. No hardware control loop, trained robot policy or production contact classifier is included.

Based on Steven Oh et al., [FACTR 2: Learning Force Sensing and Force-Aware Policies for Any Robot Arm](https://arxiv.org/abs/2606.12406) (2026). See the [project page](https://jasonjzliu.com/factr2/) and [reference code](https://github.com/philiphan0109/factr2_next). Please cite the original work when using these methods. Code released under [Apache-2.0](LICENSE). See [NOTICE](NOTICE).
