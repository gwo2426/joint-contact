"""Compare all AUBO V1–V6 presets using only separate free-motion train and validation trials."""

import argparse
import json
from pathlib import Path

import torch

from joint_contact import load, train
from joint_contact.engine import PRESETS
from joint_contact.replay import replay


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--setup", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=2048)
    args = p.parse_args()
    torch.set_num_threads(1)
    free, val = (load(path, args.setup) for path in (args.train, args.val))
    args.out.mkdir(parents=True, exist_ok=False)
    reports = {}
    for key, spec in PRESETS.items():
        if key.startswith("aubo-"):
            model = train(
                free,
                val,
                setup=args.setup,
                spec=spec,
                device=args.device,
                epochs=args.epochs,
                batch=args.batch,
            )
            torch.save(model, args.out / f"{key}.pt")
            result = replay(model, args.setup, val, free=True)
            result["best_epoch"] = model["best_epoch"]
            reports[key] = result
            print(key, result["mae"], result["unit"], flush=True)
    (args.out / "validation.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
