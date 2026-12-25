"""Repeatable toy dynamics. Never use this checkpoint on a robot."""

import json
from pathlib import Path

import numpy as np
import torch

from .data import Episode, save
from .engine import train
from .replay import plot, replay


def synthetic(seed, size, dof=6, contact=False):
    rng = np.random.default_rng(seed)
    t = np.arange(size) * 10_000_000
    w = rng.uniform(0.65, 2.1, dof)
    phase = t[:, None] * 1e-9 * w + rng.uniform(0, 6, dof)
    q, dq = 0.5 * np.sin(phase), 0.5 * w * np.cos(phase)
    cmd = q + 0.008 * dq
    tau = 0.25 * np.sin(q) + 0.1 * dq + rng.normal(0, 0.005, q.shape)
    if contact:
        for start, j in [(220, 1), (580, 4)]:
            tau[start : start + 65, j % dof] += 1.5 * np.hanning(65)
    return Episode(t, q, dq, cmd, tau, tau * 0.35)


def demo(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    parts = {
        "train": [synthetic(i, 500) for i in range(5)],
        "val": [synthetic(i, 800) for i in (5, 6, 9, 10, 11)],
        "free": [synthetic(7, 800)],
        "mixed": [synthetic(7, 800, contact=True)],
    }
    for key, episodes in parts.items():
        save(folder / (key + ".h5"), episodes, "toy")
    model = train(
        parts["train"], parts["val"], setup="toy", hidden=24, epochs=6, batch=128
    )
    torch.save(model, folder / "model.pt")
    trace = folder / "mixed.csv"
    report = {
        "synthetic": True,
        "injected_frames": [[220, 284], [580, 644]],
        "free": replay(model, "toy", parts["free"], free=True),
        "mixed": replay(model, "toy", parts["mixed"], trace=trace),
    }
    plot(trace, folder / "mixed.svg")
    (folder / "results.json").write_text(json.dumps(report, indent=2))
    return report
