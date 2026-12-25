import struct

import numpy as np
import pytest

from joint_contact.adapters import (
    COMMAND,
    CURRENT,
    ENABLE,
    POSITION,
    STATUS,
    PiperBus,
    piper_torque,
    rtde,
)


def test_current_convention():
    old = piper_torque([1000] * 6, "S-V1.8-2")
    new = piper_torque([1000] * 6, "1.8-3")
    np.testing.assert_allclose(old / new, [0.25, 0.25, 0.25, 1, 1, 1])
    with pytest.raises(ValueError):
        PiperBus("unknown")


def test_can_freshness_and_sign():
    can = PiperBus("1.8-2")

    def cycle(t, cmd=False):
        for k in ENABLE:
            can.feed(t, k, bytes(5) + bytes([64, 0, 0]))
        can.feed(t, STATUS, bytes([1]) + bytes(7))
        if cmd:
            for k in COMMAND:
                can.feed(t, k, struct.pack(">ii", 90000, -90000))
        rows = []
        for k in POSITION + CURRENT:
            rows.extend(
                can.feed(
                    t, k, struct.pack(">hhI", 0, -1000, 0) if k in CURRENT else bytes(8)
                )
            )
        return rows

    for i in range(20):
        out = cycle(i * 10_000_000, i == 0)
        if i in (0, 1) or i > 15:
            assert not out
        else:
            assert out[0]["torque"][0] == pytest.approx(-1.18125 / 4)
            assert out[0]["cmd"][1] == pytest.approx(-np.pi / 2)
    assert not cycle(300_000_000, True)
    assert not cycle(310_000_000)


def test_rtde_order_and_status():
    vectors = np.arange(30).reshape(5, 6)
    r = rtde(10, vectors, "RobotModeType.Running", "SafetyModeType.Normal")
    assert r["cmd"][0] == 12 and r["torque"][0] == 18 and r["current"][0] == 24
    with pytest.raises(ValueError):
        rtde(12, vectors, "stopped", "SafetyModeType.Normal")
