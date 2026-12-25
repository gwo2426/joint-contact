# Porting a robot

Start with existing logs. The hardware examples are passive reference adapters for particular protocols, tested with synthetic inputs here. Check vendor versions, signal semantics, control mode and site authorization before use. A recorder exiting does not stop the robot. Maintain independent limits and safeguards. Never publish credentials, private recordings or identifying configuration.

## One row per synchronized frame

Provide a fixed set of fields as JSON Lines on standard input. A two-joint example follows.

```json
{"t":10000000,"q":[0.1,-0.4],"dq":[0.02,0.0],"cmd":[0.101,-0.4],"torque":[0.31,-0.24]}
```

- `t` is an increasing signed integer in nanoseconds. Align all channels to one clock. Default rate is 100 Hz. Preserve gaps. Drop stale measurements and stale targets before emitting rows. A fresh timestamp on a stale command invalidates the estimate.
- `q` and `cmd` use radians with matching zeros and axis order. `dq` uses rad/s. Use the latest **causal** position target. Do not substitute measured positions for missing commands.
- Supply `torque` in joint-side N·m, `current` in A, or both. Each array has exactly one finite value per joint. A current-only robot can use `--target current`. Keep velocity filtering, units, per-joint gains and axis directions fixed through training and inference.
- Use one file per continuous trial. `record` buffers a finite session in RAM and writes an exclusive HDF5 file at EOF. Check the producer's exit status and expected duration before accepting a file. Run each stream in a new process or reset the estimator between sessions.

```bash
joint-contact record train.h5 --setup arm-a < train.jsonl
joint-contact check train.h5 --setup arm-a
```

For direct Python ingestion, pass arrays to `Episode(t, q, dq, cmd, torque=None, current=None)` with shape [T] for time and [T, D] for the other fields. Write `save("train.h5", [episode], "arm-a")`. Native HDF5 stores root attributes `schema=joint-contact/1` and `setup`, with one group per episode. Setup identity is caller-supplied. Change it when changing robot, tool, load, firmware, sensor gains or control mode.

The legacy reader accepts aligned single-arm groups containing `joint_pos`, `joint_vel`, `joint_cmd` and effort channels. Every channel must have `data` and matching `timestamps` in ns. It prefers `joint_torque_raw` over `measured_joint_torque` and accepts `joint_current`. It assumes physical units and never rescales legacy files. Manually verify legacy metadata, age of commands, units and setup before import. Old checkpoints cannot be loaded directly.

## PiPER linked pair

Use an existing, correctly configured Linux SocketCAN channel carrying a single linked leader/follower pair. Verify the interface and 1 Mbit/s bus independently. The reader never configures the bus or sends requests. Set `CAN_CHANNEL` and `PIPER_FIRMWARE` locally to verified values. Do not guess firmware.

```bash
python -m pip install '.[can]'
python examples/piper.py --channel "$CAN_CHANNEL" --firmware "$PIPER_FIRMWARE" --seconds 30 > pilot.jsonl &&
  joint-contact record pilot.h5 --setup piper-a < pilot.jsonl
joint-contact check pilot.h5 --setup piper-a
```

The adapter groups position targets, position feedback and signed motor current. It checks the status and six enable indications, derives velocity from consecutive positions, and interpolates measured state onto a 10 ms grid with a causal target. Gaps over 25 ms reset feedback and commands older than 150 ms are dropped. A silent or idle bus can therefore produce no valid samples. Inspect wiring and telemetry before drawing conclusions.

For the [PiPER SDK](https://github.com/agilexrobotics/piper_sdk) 0.6.1 high-speed current convention used in our port, nominal gains are 1.18125 for J1–3 and 0.95844 for J4–6 per ampere. Our compatibility rule multiplies the first three gains by 0.25 through firmware 1.8-2 and uses unity adjustment above that. This is a setup-specific estimate. Verify against the installed firmware and a reference before interpreting absolute magnitudes. Do not apply this conversion to an already calibrated torque channel.

## AUBO C5

Use a compatible vendor-provided `pyaubo_sdk` environment. Configure `AUBO_HOST`, `AUBO_USER` and `AUBO_PASSWORD` locally using your secret management process. The example requests one 100 Hz output subscription on the RTDE port. Verify that R1 is the intended C5 and that the reported current and raw joint torque have the expected units. The reader uses the host monotonic receipt clock and drops no peaks through smoothing. Timing outliers split model context. Network delay is still part of the measurement.

```bash
python examples/aubo.py --seconds 30 > pilot.jsonl &&
  joint-contact record pilot.h5 --setup c5-a < pilot.jsonl
joint-contact check pilot.h5 --setup c5-a
```

If the vendor interpreter cannot install this package, export the same JSONL fields from an existing telemetry logger and process them in a separate Python environment. For live use, pipe a validated producer into `joint-contact stream --setup c5-a --model c5.pt`. Check throughput and queue age before interpreting latency. Only load checkpoints that you trust.

## Recording plan

A practical first pass is a 30 s pilot, 600 s training, 60 s validation and 300 s separate free-motion test. Record each independently, without environmental contact, covering representative poses, slow motion, steady holds, reversals and near-task movements. Do not force joints out of the normal workspace to increase variation. Use a new dataset for held-object baselines. Examine timing, usable windows, joint spans, payload and contact history before training. Reserve additional calibration and independently annotated task trials. Never train the baseline on accidental contacts.
