"""Read-only conversion for two example telemetry sources. No SDK required."""

import re
import struct
from collections import deque

import numpy as np


def rtde(t, values, mode, safety):
    a = np.asarray(values, dtype=float)
    if str(mode) != "RobotModeType.Running" or str(safety) != "SafetyModeType.Normal":
        raise ValueError("Unexpected robot status. Stop recording")
    if a.shape != (5, 6) or not np.isfinite(a).all():
        raise ValueError("Expected five finite joint vectors")
    return dict(t=t, **dict(zip(("q", "dq", "cmd", "torque", "current"), a.tolist())))


def piper_torque(milliamps, firmware):
    """Only for the PiPER SDK 0.6.1 high-speed current convention."""
    match = re.fullmatch(r"(?:S-)?[vV]?(\d+)\.(\d+)[.-](\d+)", firmware)
    if not match:
        raise ValueError("Explicit PiPER firmware required")
    gain = 0.25 if tuple(map(int, match.groups())) <= (1, 8, 2) else 1.0
    current = np.asarray(milliamps, dtype=float)
    if current.shape != (6,) or not np.isfinite(current).all():
        raise ValueError("Expected six motor currents")
    return current * np.array([1.18125 * gain] * 3 + [0.95844] * 3) / 1000


COMMAND = tuple(range(0x155, 0x158))
POSITION = tuple(range(0x2A5, 0x2A8))
CURRENT = tuple(range(0x251, 0x257))
ENABLE = tuple(range(0x261, 0x267))
STATUS = 0x2A1


class Burst:
    def __init__(self, ids):
        self.ids = ids
        self.parts = {}

    def feed(self, t, key, data):
        if key == self.ids[0]:
            self.parts = {}
            self.start = t
        elif not self.parts or key in self.parts or t - self.start > 4_000_000:
            self.parts.clear()
            return None
        self.parts[key] = data
        if len(self.parts) == len(self.ids):
            burst, self.parts = self.parts, {}
            return burst


def _angles(parts, ids):
    return (
        np.array([struct.unpack(">ii", parts[i]) for i in ids]).flatten()
        * np.pi
        / 180000
    )


class PiperBus:
    """Linked leader and follower. Do not mix arms with overlapping CAN IDs."""

    def __init__(self, firmware):
        self.firmware = firmware
        piper_torque(np.zeros(6), firmware)
        self.last = -1
        self.status = None
        self.enabled = {}
        self._clear()

    def _clear(self):
        self.targets = deque(maxlen=256)
        self.command = Burst(COMMAND)
        self.feedback = Burst(POSITION + CURRENT)
        self.previous = self.state = None

    def feed(self, t, key, data):
        if t < self.last:
            raise ValueError("CAN time moved backwards")
        self.last = t
        if len(data) != 8:
            return []
        if key == STATUS:
            ok = data[0] in (1, 6) and data[1] == 0 and data[6:] == bytes(2)
            self.status = t if ok else None
            if not ok:
                self._clear()
        elif key in ENABLE:
            if data[5] & 0x40:
                self.enabled[key] = t
            else:
                self.enabled.pop(key, None)
                self._clear()
        elif key in COMMAND:
            parts = self.command.feed(t, key, data)
            if parts:
                self.targets.append((t, _angles(parts, COMMAND)))
        elif key in POSITION + CURRENT:
            parts = self.feedback.feed(t, key, data)
            if parts:
                return self._samples(t, parts)
        return []

    def _samples(self, t, parts):
        if (
            self.status is None
            or t - self.status > 25_000_000
            or any(
                i not in self.enabled or t - self.enabled[i] > 150_000_000
                for i in ENABLE
            )
        ):
            self._clear()
            return []
        q = _angles(parts, POSITION)
        old = self.previous
        if old is not None and not 0 < t - old[0] <= 25_000_000:
            self._clear()
            return []
        self.previous = (t, q)
        if old is None:
            return []
        dq = (q - old[1]) * (1e9 / (t - old[0]))
        ma = [struct.unpack_from(">h", parts[i], 2)[0] for i in CURRENT]
        values = np.stack([q, dq, piper_torque(ma, self.firmware)])
        prev, self.state = self.state, (t, values)
        out = []
        if prev is not None:
            period = 10_000_000
            for tick in range((prev[0] // period + 1) * period, t + 1, period):
                target = next(
                    (
                        v
                        for ts, v in reversed(self.targets)
                        if 0 <= tick - ts <= 150_000_000
                    ),
                    None,
                )
                if target is not None:
                    frac = (tick - prev[0]) / (t - prev[0])
                    pos, vel, tau = (prev[1] + frac * (values - prev[1])).tolist()
                    out.append(
                        {
                            "t": tick,
                            "q": pos,
                            "dq": vel,
                            "cmd": target.tolist(),
                            "torque": tau,
                        }
                    )
        return out
