"""Run the clean baseline training and export Stormlog artifacts."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.model import build_resnet
from shared.data import get_loaders
from shared.training_loop import train
from shared.device import get_device


def main():
    device = get_device()
    model = build_resnet().to(device)
    train_loader, val_loader = get_loaders()

    print("Running baseline (clean) training...")
    metrics = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=5,
        device=device,
        run_name="baseline",
    )

    print(f"\nBaseline results:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
