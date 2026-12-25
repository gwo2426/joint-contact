"""Score hysteresis and FIRST phase weights. Phase labels use offline look-ahead."""

import math
from dataclasses import dataclass

import numpy as np
from torch.utils.data import WeightedRandomSampler


@dataclass
class Detector:
    low: float
    high: float
    frames: int = 1

    def __post_init__(self):
        if not (0 <= self.low < self.high < math.inf and self.frames >= 1):
            raise ValueError("Require 0 <= low < high and positive confirmation length")
        self.reset()

    def reset(self):
        self.active = False
        self.count = 0

    def step(self, score):
        if not math.isfinite(score) or score < 0:
            self.reset()
            return -1
        if self.active:
            if score <= self.low:
                self.reset()
        else:
            self.count = self.count + 1 if score >= self.high else 0
            self.active = self.count >= self.frames
        return int(self.active)


def phases(states, hz=100, weights=(1.0, 2.0, 2.0)):
    """One continuous episode. Return phase IDs (-1/0/1/2) and raw sampling weights."""
    states = np.asarray(states)
    w = np.asarray(weights, dtype=float)
    if states.ndim != 1 or not np.isin(states, [-1, 0, 1]).all() or hz < 1:
        raise ValueError("Expected unknown/free/contact states and positive rate")
    if w.shape != (3,) or not np.isfinite(w).all() or min(w) <= 0:
        raise ValueError("Need three positive weights")
    label = np.where(states == 1, 2, states).astype(int)
    # Reverse pass: never propagate pre-contact across gaps or through contact.
    remaining = 0
    for i in reversed(range(len(label))):
        if states[i] == -1:
            remaining = 0
        elif states[i] == 1:
            remaining = hz
        elif remaining:
            label[i] = 1
            remaining -= 1
    return label, np.where(label < 0, 0.0, w[label])


def sampler(episode_states, hz=100, weights=(1.0, 2.0, 2.0), generator=None):
    """For a concatenated behavior-cloning training set, one index per original frame."""
    w = np.concatenate([phases(s, hz, weights)[1] for s in episode_states])
    draws = int(np.count_nonzero(w))
    if not draws:
        raise ValueError("No valid training frames")
    return WeightedRandomSampler(w, draws, replacement=True, generator=generator)
