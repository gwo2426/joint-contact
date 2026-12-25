"""Evaluate free motion or export a frame-aligned trace for offline review."""

import csv
from pathlib import Path

import numpy as np

from .engine import Estimator
from .events import phases


def replay(
    checkpoint,
    setup,
    episodes,
    *,
    frames=5,
    weights=(1.0, 2.0, 2.0),
    thresholds=None,
    trace=None,
    free=False,
):
    model = Estimator(checkpoint, setup, frames, thresholds)
    residuals, records, events, outside = [], [], 0, []
    for e, ep in enumerate(episodes):
        signals = model.spec.output(ep)
        for s in ep.segments(model.hz):
            model.reset()
            rows = []
            for i in range(s.start, s.stop):
                r = model.step(
                    int(ep.t[i]),
                    ep.q[i],
                    ep.dq[i],
                    ep.cmd[i],
                    **{model.spec.target: signals[i]},
                )
                if r is None:
                    rows.append([-1, "", *([""] * model.dof)])
                    continue
                events += int(r["contact"] == 1 and (not rows or rows[-1][0] != 1))
                residuals.append(r["residual"])
                rows.append([r["contact"], r["score"], *r["residual"]])
                outside.append(
                    (ep.q[i] < checkpoint["train_min"].numpy())
                    | (ep.q[i] > checkpoint["train_max"].numpy())
                )
            labels, w = phases([r[0] for r in rows], model.hz, weights)
            for i, (row, phase, weight) in enumerate(zip(rows, labels, w), s.start):
                records.append([e, i, ep.t[i], phase, weight, *row])
    if not residuals:
        raise ValueError("No valid predictions")
    if trace:
        with Path(trace).open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "episode",
                    "frame",
                    "time_ns",
                    "phase",
                    "weight",
                    "contact",
                    "score_" + model.spec.unit,
                    *[f"J{i + 1}_{model.spec.unit}" for i in range(model.dof)],
                ]
            )
            writer.writerows(records)
    a = np.abs(residuals)
    report = {
        "valid": len(a),
        "unknown": len(records) - len(a),
        "unit": model.spec.unit,
        "candidate_events": events,
        "active_frames": sum(int(r[5]) == 1 for r in records),
        "outside_train_angle_fraction": np.mean(outside, axis=0).tolist(),
        "p99_abs": np.quantile(a, 0.99, axis=0).tolist(),
    }
    if free:
        report.update(
            mae_per_joint=a.mean(0).tolist(),
            mae=float(a.mean()),
            false_events_per_valid_min=events * 60 * model.hz / len(a),
        )
    return report


def plot(trace, path):
    """Produce a compact SVG with per-axis scales, gaps and contact bands."""
    with open(trace, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    axes = header[7:]
    if not axes or not rows:
        raise ValueError("Empty trace")
    unit = header[6].split("_")[-1]
    if unit not in ("Nm", "A"):
        raise ValueError("Unexpected units")
    width, height = 1000, 118 + 80 * len(axes)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#101d2a"/>',
        '<g font-family="monospace" fill="#edf7ff">',
        '<text x="26" y="35" font-size="19">Joint residuals</text>',
        '<text x="464" y="34" font-size="13" fill="#fbb876">Orange = candidate   /   Gray = unknown   /   Frame index</text>',
    ]

    def x(i):
        return 136 + 828 * i / len(rows)

    start = 0
    for i in range(1, len(rows) + 1):
        flag = rows[start][5]
        if i == len(rows) or rows[i][5] != flag:
            if flag != "0":
                color = "#ff9933" if flag == "1" else "#8793a4"
                svg.append(
                    f'<rect x="{x(start):.2f}" y="60" width="{x(i) - x(start):.2f}" '
                    f'height="{80 * len(axes)}" fill="{color}" opacity=".26"/>'
                )
            start = i
    for j in range(len(axes)):
        values = [float(r[7 + j]) if r[7 + j] else None for r in rows]
        top = max(abs(v) for v in values if v is not None)
        y = 100 + j * 80
        svg.extend(
            [
                f'<text x="26" y="{y - 4}">J{j + 1}</text>',
                f'<text x="26" y="{y + 14}" font-size="12">±{top:.3g} {unit}</text>',
                f'<path d="M136 {y}H964" stroke="#45586d"/>',
            ]
        )
        line, pen = [], "M"
        for i, v in enumerate(values):
            if v is None:
                pen = "M"
                continue
            if i and rows[i][0] != rows[i - 1][0]:
                pen = "M"
            line.append(f"{pen}{x(i):.1f},{y - 32 * v / (top or 1):.1f}")
            pen = "L"
        svg.append(
            f'<path d="{"".join(line)}" fill="none" stroke="#67e5cd" stroke-width="1.4"/>'
        )
    for i in np.linspace(0, len(rows) - 1, 5, dtype=int):
        svg.append(
            f'<text x="{x(i)}" y="{height - 24}" text-anchor="middle">{i}</text>'
        )
    with Path(path).open("x", encoding="utf8") as f:
        f.write("\n".join(svg + ["</g></svg>"]))
