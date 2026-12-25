import argparse
import json
import sys
from pathlib import Path

import torch

from .data import Episode, describe, load, save
from .demo import demo
from .engine import PRESETS, Estimator, Features, train
from .replay import plot, replay


def parser():
    p = argparse.ArgumentParser(prog="joint-contact")
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("demo").add_argument("folder")
    for action in ("check", "record", "train", "replay", "stream"):
        c = sub.add_parser(action)
        c.add_argument(
            "--setup", required=True, help="Robot, tool, load and signal profile ID"
        )
        if action in ("check", "record", "replay"):
            c.add_argument("path")
        if action in ("train", "check"):
            c.add_argument("--hz", type=int, default=100)
            c.add_argument("--history", type=int, default=50)
        if action in ("train", "replay", "stream"):
            c.add_argument("--model", required=True, type=Path)
        if action == "train":
            c.add_argument("--train", required=True, nargs="+")
            c.add_argument("--val", required=True, nargs="+")
            c.add_argument("--preset", choices=list(PRESETS), default="next")
            c.add_argument("--target", choices=["current", "torque"])
            c.add_argument("--direction", action="store_true")
            c.add_argument("--floor-deg", type=float)
            c.add_argument("--omit-angle", type=int)
            c.add_argument("--epochs", type=int, default=200)
            c.add_argument("--batch", type=int, default=2048)
            c.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
            c.add_argument("--seed", type=int, default=0)
        if action in ("stream", "replay"):
            c.add_argument("--frames", type=int, default=5)
            c.add_argument("--thresholds", nargs=2, type=float, metavar=("LOW", "HIGH"))
        if action == "replay":
            c.add_argument(
                "--free", action="store_true", help="Confirmed contact-free recording"
            )
            c.add_argument("--trace", type=Path)
            c.add_argument("--plot", type=Path)
            c.add_argument("--weights", type=float, nargs=3, default=(1.0, 2.0, 2.0))
    return p


def rows():
    for line in sys.stdin:
        if line.strip():
            yield json.loads(line)


def record(path, setup):
    # Finite JSONL sessions. Only save after EOF and full validation.
    data = list(rows())
    if not data:
        raise ValueError("Empty input")
    fields = set(data[0])
    if any(set(row) != fields for row in data):
        raise ValueError("Telemetry fields changed")
    ep = Episode(**{k: [r[k] for r in data] for k in fields})
    save(path, [ep], setup)
    return {"frames": len(data)}


def run(a):
    if a.action == "demo":
        return demo(a.folder)
    if a.action == "record":
        return record(a.path, a.setup)
    if a.action == "check":
        return describe(load(a.path, a.setup), a.hz, a.history)
    if a.action == "train":
        if a.model.exists():
            raise FileExistsError(a.model)
        spec = PRESETS[a.preset]
        if any(
            (a.direction, a.omit_angle is not None, a.target, a.floor_deg is not None)
        ):
            if a.preset != "next":
                raise ValueError("Use custom features with the default preset only")
            spec = Features(
                a.target or "torque", a.direction, a.omit_angle, a.floor_deg or 0.0
            )
        free, val = [
            [ep for path in group for ep in load(path, a.setup)]
            for group in (a.train, a.val)
        ]
        c = train(
            free,
            val,
            setup=a.setup,
            spec=spec,
            hz=a.hz,
            history=a.history,
            epochs=a.epochs,
            batch=a.batch,
            device=a.device,
            seed=a.seed,
        )
        with a.model.open("xb") as f:
            torch.save(c, f)
        return {
            k: c[k]
            for k in (
                "best_epoch",
                "train_windows",
                "val_windows",
                "spec",
                "dims",
                "low",
                "high",
                "hz",
                "history",
            )
        }
    c = torch.load(a.model, map_location="cpu", weights_only=True)
    if a.action == "stream":
        model = Estimator(c, a.setup, a.frames, a.thresholds)
        for r in rows():
            prediction = model.step(**r)
            print(json.dumps(prediction or {"t": r["t"], "contact": -1}), flush=True)
        return
    if a.plot and not a.trace:
        raise ValueError("--plot requires --trace")
    result = replay(
        c,
        a.setup,
        load(a.path, a.setup),
        frames=a.frames,
        weights=a.weights,
        thresholds=a.thresholds,
        trace=a.trace,
        free=a.free,
    )
    if a.plot:
        plot(a.trace, a.plot)
    return result


def main():
    torch.set_num_threads(1)
    result = run(parser().parse_args())
    if result is not None:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
