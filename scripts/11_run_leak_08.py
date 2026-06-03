"""Run Leak 8: Detached Graph Fragments (leaky and fixed)."""

import importlib
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.model import build_resnet
from shared.data import get_loaders
from shared.training_loop import train
from shared.device import get_device, empty_cache

leaky = importlib.import_module("leaks.08_detached_graph_fragments.leaky")
fixed = importlib.import_module("leaks.08_detached_graph_fragments.fixed")


def main():
    device = get_device()
    train_loader, val_loader = get_loaders()

    # Leaky run
    print("Leak 8 (detached graph fragments): leaky run...")
    model = build_resnet().to(device)
    leaky_metrics = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=5,
        device=device,
        run_name="leak_08_leaky",
        train_step_fn=leaky.leaky_train_step,
        setup_fn=leaky.setup,
        teardown_fn=leaky.teardown,
    )
    del model
    empty_cache(device)

    # Fixed run
    print("\nLeak 8 (detached graph fragments): fixed run...")
    model = build_resnet().to(device)
    fixed_metrics = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=5,
        device=device,
        run_name="leak_08_fixed",
        train_step_fn=fixed.fixed_train_step,
        setup_fn=fixed.setup,
        teardown_fn=fixed.teardown,
    )

    ratio = leaky_metrics["peak_allocated_mb"] / max(fixed_metrics["peak_allocated_mb"], 0.01)
    print(f"\nLeak 8 results:")
    print(f"  Leaky peak: {leaky_metrics['peak_allocated_mb']} MB")
    print(f"  Fixed peak: {fixed_metrics['peak_allocated_mb']} MB")
    print(f"  Ratio: {ratio:.2f}x")


if __name__ == "__main__":
    main()
