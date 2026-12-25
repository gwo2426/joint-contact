"""Stateless NEXT-style training, calibration and per-frame inference."""

import math
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from .data import Episode
from .events import Detector


@dataclass(frozen=True)
class Features:
    target: str = "torque"
    direction: bool = False
    omit_angle: int | None = None  # one-based joint index
    floor_deg: float = 0.0

    def __post_init__(self):
        if (
            self.target not in ("torque", "current")
            or not 0 <= self.floor_deg < math.inf
        ):
            raise ValueError("Invalid signal or angle floor")

    @property
    def unit(self):
        return "Nm" if self.target == "torque" else "A"

    def inputs(self, ep):
        q = ep.q
        if self.omit_angle is not None:
            if not 1 <= self.omit_angle <= q.shape[1]:
                raise ValueError("Omitted joint out of range")
            q = np.delete(q, self.omit_angle - 1, axis=1)
        parts = [q, ep.dq, ep.cmd - ep.q]
        if self.direction:
            parts.append(np.sign(ep.dq))
        return np.hstack(parts)

    def output(self, ep):
        y = getattr(ep, self.target)
        if y is None:
            raise ValueError(f"Missing {self.target}")
        return y


PRESETS = {
    "next": Features(),
    "piper-v4": Features(),
    "aubo-v1": Features(),
    "aubo-v2": Features(direction=True),
    "aubo-v3": Features("current"),
    "aubo-v4": Features(direction=True, omit_angle=5),
    "aubo-v5": Features("current", omit_angle=5),
    "aubo-v6": Features(direction=True, floor_deg=1.0),
}


class Network(nn.Module):
    def __init__(self, width, dof, hidden):
        super().__init__()
        self.rnn = nn.LSTM(width, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(
            nn.Linear(hidden, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, dof)
        )

    def forward(self, x):
        sequence, _ = self.rnn(x)
        return self.head(sequence[:, -1])


def _windows(episodes, spec, hz, history, norm=None):
    xs, ys, ends = [], [], []
    base = 0
    for ep in episodes:
        for s in ep.segments(hz):
            if s.stop - s.start >= history:
                ends.extend(range(base + s.start + history - 1, base + s.stop))
        xs.append(spec.inputs(ep))
        ys.append(spec.output(ep))
        base += len(ep.t)
    if not ends:
        raise ValueError("No complete windows. Check timestamps and requested Hz")
    x, y = (torch.from_numpy(np.vstack(group)) for group in (xs, ys))
    if norm is None:
        # Each training window contributes equally. Compute moments without
        # materializing all overlapping windows in memory.
        ids = torch.tensor(ends)
        counts = (
            torch.bincount(ids - history + 1, minlength=len(x) + 1)
            - torch.bincount(ids + 1, minlength=len(x) + 1)
        ).cumsum(0)[:-1]
        weights = counts.double() / counts.sum()
        mx = weights @ x.double()
        sx = (weights @ (x.double() - mx).square()).sqrt().float() + 1e-6
        labels = y[ids].double()
        n = y.size(1) - int(spec.omit_angle is not None)
        sx[:n].clamp_min_(math.radians(spec.floor_deg))
        norm = {
            "mx": mx.float(),
            "sx": sx,
            "my": labels.mean(0).float(),
            "sy": labels.std(0, unbiased=False).float() + 1e-6,
        }
    if y.size(1) != len(norm["my"]):
        raise ValueError("Inconsistent joint count")
    x = (x - norm["mx"]) / norm["sx"]
    y = (y - norm["my"]) / norm["sy"]
    # Unfold produces a view. Only each minibatch materializes overlapping windows.
    windows = x.unfold(0, history, 1).transpose(1, 2)
    return windows, y, torch.tensor(ends), norm


def train(
    free,
    validation,
    *,
    setup,
    spec=Features(),
    hz=100,
    history=50,
    hidden=128,
    epochs=200,
    batch=2048,
    seed=0,
    device="cpu",
):
    """Use separate, confirmed free-motion trials for fitting and model selection."""
    if min(epochs, batch, history, hidden) < 1 or not setup.strip():
        raise ValueError("Check training parameters and setup")
    if any(
        a is b or (np.array_equal(a.q, b.q) and np.array_equal(a.cmd, b.cmd))
        for a in free
        for b in validation
    ):
        raise ValueError("Repeated trajectory across splits")
    torch.manual_seed(seed)
    x, y, idx, norm = _windows(free, spec, hz, history)
    vx, vy, vi, _ = _windows(validation, spec, hz, history, norm)
    dims = {"width": x.size(-1), "dof": y.size(-1), "hidden": hidden}
    net = Network(**dims).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=1e-6)
    best, stale, curve, state = float("inf"), 0, [], None
    significant = best
    for epoch in range(1, epochs + 1):
        net.train()
        for i in idx[torch.randperm(len(idx))].split(batch):
            opt.zero_grad(set_to_none=True)
            output = net(x[i - history + 1].to(device))
            loss = nn.functional.mse_loss(output, y[i].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat(
                [net(vx[i - history + 1].to(device)).cpu() for i in vi.split(batch)]
            )
            residual = (vy[vi] - pred) * norm["sy"]
            mse = (vy[vi] - pred).square().mean().item()
        if not math.isfinite(mse):
            raise ValueError("Nonfinite validation loss")
        curve.append(mse)
        if mse < best:
            best = mse
            state = {
                k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()
            }
            best_epoch = epoch
            scores = residual.abs().sum(1).numpy()
        if mse < significant - 1e-5:
            significant, stale = mse, 0
        elif epoch > 10:
            stale += 1
            if stale >= 20:
                break
    low, high = np.quantile(scores, [0.95, 0.999]).tolist()
    if high <= low:
        raise ValueError("Degenerate thresholds. Record more varied validation motion")
    return {
        "schema": 1,
        "setup": setup,
        "dims": dims,
        "hz": hz,
        "history": history,
        "spec": asdict(spec),
        "norm": norm,
        "model": state,
        "low": low,
        "high": high,
        "best_epoch": best_epoch,
        "val_mse": curve,
        "train_windows": len(idx),
        "val_windows": len(vi),
        "train_min": torch.from_numpy(np.vstack([e.q for e in free]).min(0)),
        "train_max": torch.from_numpy(np.vstack([e.q for e in free]).max(0)),
        "batch": batch,
        "seed": seed,
        "max_epochs": epochs,
    }


class Estimator:
    def __init__(self, checkpoint, setup, frames=5, thresholds=None):
        c = checkpoint
        if c["schema"] != 1 or c["setup"] != setup:
            raise ValueError("Wrong model schema or setup")
        self.spec = Features(**c["spec"])
        self.hz, self.history = c["hz"], c["history"]
        self.dof = c["dims"]["dof"]
        self.norm = c["norm"]
        self.net = Network(**c["dims"])
        self.net.load_state_dict(c["model"])
        self.net.eval()
        self.detector = Detector(*(thresholds or (c["low"], c["high"])), frames)
        self.buf = deque(maxlen=self.history)
        self.reset()

    def reset(self):
        self.buf.clear()
        self.detector.reset()
        self.last = None

    @torch.inference_mode()
    def step(self, t, q, dq, cmd, torque=None, current=None):
        """Input from one synchronized frame. Return None during warmup."""
        try:
            ep = Episode(
                np.array([t]),
                [q],
                [dq],
                [cmd],
                None if torque is None else [torque],
                None if current is None else [current],
            )
            if ep.q.shape[1] != self.dof:
                raise ValueError("Unexpected joint count")
            measured = self.spec.output(ep)[0]
            if self.last is not None:
                delta = (t - self.last) * self.hz / 1e9
                if delta <= 0:
                    raise ValueError("Out-of-order telemetry")
                if not 0.5 <= delta <= 1.5:
                    self.reset()
            self.last = t
            self.buf.append(torch.from_numpy(self.spec.inputs(ep)[0]))
            if len(self.buf) < self.history:
                return None
            m = self.norm
            x = (torch.stack(list(self.buf)) - m["mx"]) / m["sx"]
            y = self.net(x[None])[0] * m["sy"] + m["my"]
            residual = measured - y.numpy()
            score = float(np.abs(residual).sum())
            if not math.isfinite(score):
                raise ValueError("Nonfinite prediction")
            return {
                "t": int(t),
                "unit": self.spec.unit,
                "residual": residual.tolist(),
                "score": score,
                "contact": self.detector.step(score),
            }
        except Exception:
            self.reset()
            raise
