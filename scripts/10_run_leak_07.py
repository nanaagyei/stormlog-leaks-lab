"""Run Leak 7: Retained Validation Outputs (leaky and fixed)."""

import importlib
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.model import build_resnet
from shared.data import get_loaders
from shared.training_loop import train
from shared.device import get_device, empty_cache

leaky = importlib.import_module("leaks.07_retained_val_outputs.leaky")
fixed = importlib.import_module("leaks.07_retained_val_outputs.fixed")


def main():
    import gc

    device = get_device()
    train_loader, val_loader = get_loaders()

    # Leaky run -- this leak is severe (OOM'd a 24 GB A30).
    # On MPS it will also OOM at ~20 GB.
    print("Leak 7 (retained val outputs): leaky run...")
    model = build_resnet().to(device)
    leaky_metrics = None
    try:
        leaky_metrics = train(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=5,
            device=device,
            run_name="leak_07_leaky",
            train_step_fn=leaky.leaky_train_step,
            setup_fn=leaky.setup,
            teardown_fn=leaky.teardown,
        )
    except (RuntimeError, MemoryError) as e:
        print(f"  Leak 7 leaky OOM: {e}")
        # Clean up the leak's cached data to free MPS memory
        if hasattr(leaky, '_val_cache'):
            leaky._val_cache.clear()
        if hasattr(leaky, 'teardown'):
            try:
                leaky.teardown()
            except Exception:
                pass
    del model
    gc.collect()
    empty_cache(device)
    # Give MPS pool time to reclaim after OOM
    import time
    time.sleep(2)
    gc.collect()
    empty_cache(device)

    # Fixed run
    print("\nLeak 7 (retained val outputs): fixed run...")
    model = build_resnet().to(device)
    fixed_metrics = None
    try:
        fixed_metrics = train(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=5,
            device=device,
            run_name="leak_07_fixed",
            train_step_fn=fixed.fixed_train_step,
            setup_fn=fixed.setup,
            teardown_fn=fixed.teardown,
        )
    except (RuntimeError, MemoryError) as e:
        print(f"  Leak 7 fixed OOM (MPS pool contaminated from leaky run): {e}")

    print(f"\nLeak 7 results:")
    if leaky_metrics:
        print(f"  Leaky peak: {leaky_metrics['peak_allocated_mb']} MB")
    else:
        print(f"  Leaky: OOM on MPS at ~20 GB (most severe leak in catalog)")
    if fixed_metrics:
        print(f"  Fixed peak: {fixed_metrics['peak_allocated_mb']} MB")
        if leaky_metrics:
            ratio = leaky_metrics["peak_allocated_mb"] / max(fixed_metrics["peak_allocated_mb"], 0.01)
            print(f"  Ratio: {ratio:.2f}x")
    else:
        print(f"  Fixed: could not run (MPS pool contaminated after OOM)")


if __name__ == "__main__":
    main()
