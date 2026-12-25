"""Subscribe to AUBO C5 feedback. Use an authorized local SDK installation."""

import argparse
import json
import os
import queue
import time

from joint_contact.adapters import rtde

FIELDS = [
    "R1_actual_q",
    "R1_actual_qd",
    "R1_target_q",
    "R1_joint_torque_sensor",
    "R1_actual_current",
    "R1_robot_mode",
    "R1_safety_mode",
]


def main():
    import pyaubo_sdk

    p = argparse.ArgumentParser()
    p.add_argument("--seconds", required=True, type=int)
    args = p.parse_args()
    client = pyaubo_sdk.RtdeClient()
    fifo = queue.Queue(maxsize=100)
    errors = []

    def callback(parser):
        if errors:
            return
        try:
            now = time.monotonic_ns()
            values = [parser.popVectorDouble() for _ in range(5)]
            fifo.put_nowait(
                rtde(now, values, parser.popRobotModeType(), parser.popSafetyModeType())
            )
        except (
            ValueError,
            RuntimeError,
            TypeError,
            AttributeError,
            IndexError,
            queue.Full,
        ) as exc:
            errors.append(exc)

    try:
        client.connect(os.environ["AUBO_HOST"], 30010)
        if not client.hasConnected():
            raise ConnectionError("RTDE unavailable")
        client.login(os.environ["AUBO_USER"], os.environ["AUBO_PASSWORD"])
        if not client.hasLogined() or not set(FIELDS).issubset(client.getOutputMaps()):
            raise RuntimeError("Check RTDE login or available channels")
        topic = client.setTopic(False, FIELDS, 100.0, 7)
        if topic < 0 or client.subscribe(topic, callback) != 0:
            raise RuntimeError("Output subscription failed")
        end = time.monotonic() + args.seconds
        while time.monotonic() < end:
            if errors:
                raise RuntimeError("Invalid RTDE stream") from errors[0]
            try:
                row = fifo.get(timeout=1.0)
            except queue.Empty:
                raise TimeoutError("RTDE timeout") from None
            if time.monotonic_ns() - row["t"] > 200_000_000:
                raise RuntimeError("Stale RTDE stream")
            print(json.dumps(row, allow_nan=False), flush=True)
    finally:
        client.disconnect()


if __name__ == "__main__":
    main()
