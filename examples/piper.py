"""Observe an existing SocketCAN interface. No bus setup, queries or motion."""

import argparse
import json
import time

from joint_contact.adapters import PiperBus


def main():
    import can

    p = argparse.ArgumentParser()
    p.add_argument("--channel", required=True)
    p.add_argument("--firmware", required=True)
    p.add_argument("--seconds", type=int, required=True)
    args = p.parse_args()
    listener = PiperBus(args.firmware)
    end = time.monotonic() + args.seconds
    with can.Bus(
        interface="socketcan", channel=args.channel, ignore_config=True
    ) as bus:
        while time.monotonic() < end:
            msg = bus.recv(0.1)
            if (
                msg is not None
                and msg.is_rx
                and not (
                    msg.is_extended_id or msg.is_error_frame or msg.is_remote_frame
                )
            ):
                stamp = round(msg.timestamp * 1e9)
                for row in listener.feed(stamp, msg.arbitration_id, bytes(msg.data)):
                    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
