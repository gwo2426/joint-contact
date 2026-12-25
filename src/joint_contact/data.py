"""A recording is a list of episodes. Times are integer nanoseconds."""

from dataclasses import dataclass

import h5py
import numpy as np


@dataclass
class Episode:
    t: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    cmd: np.ndarray
    torque: np.ndarray | None = None
    current: np.ndarray | None = None

    def __post_init__(self):
        t = np.asarray(self.t)
        if t.ndim != 1 or not len(t) or t.dtype.kind != "i" or (np.diff(t) <= 0).any():
            raise ValueError("Need increasing signed integer timestamps in ns")
        self.t = t.astype(np.int64)
        if np.ndim(self.q) != 2 or not np.shape(self.q)[1]:
            raise ValueError("Expected q with shape (frames, joints)")
        width = np.shape(self.q)[1]
        if self.torque is None and self.current is None:
            raise ValueError("Supply at least one measured signal")
        for name in ("q", "dq", "cmd", "torque", "current"):
            val = getattr(self, name)
            if val is None and name in ("torque", "current"):
                continue
            a = np.asarray(val, dtype=np.float32)
            if a.shape != (len(t), width) or not np.isfinite(a).all():
                raise ValueError(f"Bad values or shape for {name}")
            setattr(self, name, a)

    def segments(self, hz):
        """Split timing breaks without inventing measurements."""
        if not 0 < hz <= 10000:
            raise ValueError("Check sample rate")
        cuts = np.where(np.abs(np.diff(self.t) * (hz / 1e9) - 1) > 0.5)[0] + 1
        for left, right in zip([0, *cuts], [*cuts, len(self.t)]):
            yield slice(left, right)


def save(path, episodes, setup):
    if not setup.strip() or not episodes:
        raise ValueError("Specify setup ID and nonempty recording")
    with h5py.File(path, "x") as f:
        f.attrs.update(schema="joint-contact/1", setup=setup)
        for i, ep in enumerate(episodes):
            group = f.create_group(f"ep_{i:06d}")
            for k, v in vars(ep).items():
                if v is not None:
                    group.create_dataset(k, data=v, compression="gzip")


def _legacy(group):
    # PiPER torque is already scaled in the recording. Prefer AUBO raw torque.
    t = group["joint_pos/timestamps"][:]

    def signal(name):
        g = group[name]
        if not np.array_equal(t, g["timestamps"][:]):
            raise ValueError(f"Timestamp mismatch in {name}")
        return g["data"][:]

    key = "joint_torque_raw" if "joint_torque_raw" in group else "measured_joint_torque"
    return Episode(
        t,
        signal("joint_pos"),
        signal("joint_vel"),
        signal("joint_cmd"),
        signal(key) if key in group else None,
        signal("joint_current") if "joint_current" in group else None,
    )


def load(path, setup):
    with h5py.File(path, "r") as f:
        if f.attrs.get("schema") == "joint-contact/1":
            if f.attrs["setup"] != setup:
                raise ValueError("Wrong setup ID")
            episodes = [Episode(**{k: g[k][:] for k in g}) for g in f.values()]
        else:
            # Caller must verify the robot/tool identity on legacy files.
            episodes = [_legacy(g) for g in f.values() if "joint_pos" in g]
    if not episodes or len({e.q.shape[1] for e in episodes}) != 1:
        raise ValueError("Expected aligned single-arm episodes with consistent DOF")
    return episodes


def describe(episodes, hz, history):
    if history < 1:
        raise ValueError("Invalid window size")
    q = np.vstack([e.q for e in episodes]).astype(float)
    segments = [s.stop - s.start for e in episodes for s in e.segments(hz)]
    signals = [
        k
        for k in ("torque", "current")
        if all(getattr(e, k) is not None for e in episodes)
    ]
    return {
        "frames": len(q),
        "joints": q.shape[1],
        "signals": signals,
        "segments": len(segments),
        "windows": sum(max(0, n - history + 1) for n in segments),
        "std_deg": np.rad2deg(q.astype(float).std(0)).round(5).tolist(),
        "span_deg": np.rad2deg(np.ptp(q, axis=0)).round(4).tolist(),
    }
