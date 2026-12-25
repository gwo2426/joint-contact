import csv
import io
import json

import h5py
import numpy as np
import pytest
import torch

from joint_contact import (
    Detector,
    Episode,
    Estimator,
    load,
    phases,
    sampler,
    save,
    train,
)
from joint_contact.cli import main
from joint_contact.data import describe
from joint_contact.demo import synthetic
from joint_contact.engine import PRESETS, Features, _windows

torch.set_num_threads(1)


def test_hdf5_and_gaps(tmp_path):
    ep = synthetic(0, 130, dof=7)
    ep.t[60:] += 50_000_000
    save(tmp_path / "x.h5", [ep, ep], "tool-a")
    episodes = load(tmp_path / "x.h5", "tool-a")
    with pytest.raises(ValueError):
        load(tmp_path / "x.h5", "tool-b")
    with pytest.raises(FileExistsError):
        save(tmp_path / "x.h5", [ep], "tool-a")
    info = describe(episodes, 100, 50)
    assert info["windows"] == 64 and info["segments"] == 4
    windows, _, ends, norm = _windows(episodes, Features(), 100, 50)
    assert ends.tolist() == [
        base + i for base in (0, 130) for i in [*range(49, 60), *range(109, 130)]
    ]
    selected = windows[ends - 49]
    assert selected.shape == (64, 50, 21)
    assert selected.mean((0, 1)).abs().max() < 0.0001
    assert len(norm["my"]) == 7


def test_legacy_prefers_raw_and_checks_time(tmp_path):
    path = tmp_path / "legacy.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("ep_0000")
        for k in (
            "joint_pos",
            "joint_vel",
            "joint_cmd",
            "joint_torque_raw",
            "measured_joint_torque",
            "joint_current",
        ):
            g[k + "/data"] = np.ones((55, 6)) * (k == "joint_torque_raw")
            g[k + "/timestamps"] = np.arange(55) * 10_000_000
    assert load(path, "legacy")[0].torque.min() == 1
    with h5py.File(path, "r+") as f:
        f["ep_0000/joint_vel/timestamps"][0] = 1
    with pytest.raises(ValueError, match="mismatch"):
        load(path, "legacy")


@pytest.mark.parametrize(
    "name,width,unit",
    [
        ("piper-v4", 18, "Nm"),
        ("aubo-v1", 18, "Nm"),
        ("aubo-v2", 24, "Nm"),
        ("aubo-v3", 18, "A"),
        ("aubo-v4", 23, "Nm"),
        ("aubo-v5", 17, "A"),
        ("aubo-v6", 24, "Nm"),
    ],
)
def test_variants_and_stream(name, width, unit):
    ep, other = synthetic(0, 100), synthetic(1, 100)
    ep.q[:, 4] = 1.0
    spec = PRESETS[name]
    c = train([ep], [other], setup="test", spec=spec, hidden=8, epochs=1, batch=16)
    assert c["dims"]["width"] == width
    if spec.floor_deg:
        assert c["norm"]["sx"][4].item() == pytest.approx(np.pi / 180)
    if spec.omit_angle:
        np.testing.assert_allclose(spec.inputs(ep)[:, 15], ep.cmd[:, 4] - ep.q[:, 4])
    m = Estimator(c, "test")
    with pytest.raises(ValueError):
        Estimator(c, "other")

    def step(i):
        return m.step(
            int(ep.t[i]), ep.q[i], ep.dq[i], ep.cmd[i], ep.torque[i], ep.current[i]
        )

    assert all(step(i) is None for i in range(49))
    pred = step(49)
    assert pred["unit"] == unit
    x, y, _, norm = _windows([ep], spec, 100, 50, c["norm"])
    with torch.no_grad():
        expected = (y[49] - m.net(x[:1])[0]) * norm["sy"]
    np.testing.assert_allclose(pred["residual"], expected.numpy(), atol=1e-5)
    assert step(55) is None
    with pytest.raises(ValueError):
        step(55)
    assert not m.buf


def test_hysteresis_reset_and_first():
    d = Detector(1, 3, 2)
    assert [d.step(s) for s in (3, 2, 3, 3, 2, 1, 4, np.nan, 4)] == [
        0,
        0,
        0,
        1,
        1,
        0,
        0,
        -1,
        0,
    ]
    label, w = phases([0, 0, -1, 0, 1, 0, 1, 0], hz=2, weights=[1, 3, 4])
    assert label.tolist() == [0, 0, -1, 1, 2, 1, 2, 0]
    assert w.tolist() == [1, 1, 0, 3, 4, 3, 4, 1]
    s = sampler([[0, 0], [-1, 0, 1]])
    assert s.weights.tolist() == [1, 1, 0, 2, 2]
    assert len(s) == 4
    with pytest.raises(ValueError):
        sampler([[-1]])


def test_no_leakage_or_invalid_data():
    e = synthetic(0, 55)
    with pytest.raises(ValueError, match="Repeated"):
        train([e], [synthetic(0, 55)], setup="test")
    with pytest.raises(ValueError):
        Episode(e.t, e.q, e.dq, e.cmd, np.full_like(e.q, np.nan))
    with pytest.raises(ValueError):
        Episode(e.t[::-1], e.q, e.dq, e.cmd, e.torque)
    with pytest.raises(ValueError):
        Features("current").output(Episode(e.t, e.q, e.dq, e.cmd, e.torque))


def test_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def invoke(*args, stdin=""):
        monkeypatch.setattr("sys.argv", ["joint-contact", *args, "--setup", "test"])
        monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
        main()
        return capsys.readouterr().out

    ep = synthetic(7, 80, dof=3)
    stream = "\n".join(
        json.dumps(
            {
                "t": int(t),
                "q": q.tolist(),
                "dq": dq.tolist(),
                "cmd": c.tolist(),
                "torque": y.tolist(),
            }
        )
        for t, q, dq, c, y in zip(ep.t, ep.q, ep.dq, ep.cmd, ep.torque)
    )
    invoke("record", "a.h5", stdin=stream)
    save("b.h5", [synthetic(6, 80, dof=3)], "test")
    assert json.loads(invoke("check", "a.h5"))["windows"] == 31
    invoke(
        "train", "--train", "a.h5", "--val", "b.h5", "--model", "m.pt", "--epochs", "1"
    )
    res = json.loads(
        invoke(
            "replay",
            "a.h5",
            "--model",
            "m.pt",
            "--trace",
            "a.csv",
            "--plot",
            "a.svg",
            "--free",
        )
    )
    assert res["valid"] == 31 and len(res["mae_per_joint"]) == 3
    assert (tmp_path / "a.svg").read_text().startswith("<svg")
    frames = [
        json.loads(r)
        for r in invoke("stream", "--model", "m.pt", stdin=stream).splitlines()
    ]
    with open("a.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(frames) == 80
    assert [int(r["contact"]) for r in rows] == [f["contact"] for f in frames]
    assert float(rows[-1]["score_Nm"]) == pytest.approx(frames[-1]["score"])
    assert float(rows[48]["weight"]) == 0
