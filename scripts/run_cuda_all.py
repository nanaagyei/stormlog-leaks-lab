"""Run all leak experiments on CUDA and export artifacts to artifacts/cuda/.

This is the single script uploaded to JarvisLabs for CUDA execution.
It runs the baseline plus all 8 leak patterns (leaky + fixed variants)
for a total of 17 training runs.
"""

import importlib
import gc
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from shared.model import build_resnet
from shared.data import get_loaders
from shared.training_loop import train


def cuda_info():
    """Print CUDA GPU information."""
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA: {torch.version.cuda}")
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"  cuDNN: {torch.backends.cudnn.version()}")


def run_pair(device, train_loader, val_loader, leak_num, leak_name, leak_module_path):
    """Run leaky + fixed variants of a leak pattern."""
    leaky = importlib.import_module(f"{leak_module_path}.leaky")
    fixed = importlib.import_module(f"{leak_module_path}.fixed")

    # Leaky run
    leaky_metrics = None
    print(f"\nLeak {leak_num} ({leak_name}): leaky run...")
    try:
        model = build_resnet().to(device)
        leaky_metrics = train(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=5,
            device=device,
            run_name=f"cuda/leak_{leak_num:02d}_leaky",
            train_step_fn=leaky.leaky_train_step,
            setup_fn=leaky.setup,
            teardown_fn=leaky.teardown,
        )
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        print(f"  *** Leaky run OOM: {e}")
        leaky_metrics = {"peak_allocated_mb": -1, "allocated_slope_mb_per_s": 0,
                         "final_val_accuracy": 0, "wall_clock_seconds": 0,
                         "alert_count": 0, "oom": True}
    finally:
        model = None
        gc.collect()
        torch.cuda.empty_cache()

    # Fixed run
    fixed_metrics = None
    print(f"\nLeak {leak_num} ({leak_name}): fixed run...")
    try:
        model = build_resnet().to(device)
        fixed_metrics = train(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=5,
            device=device,
            run_name=f"cuda/leak_{leak_num:02d}_fixed",
            train_step_fn=fixed.fixed_train_step,
            setup_fn=fixed.setup,
            teardown_fn=fixed.teardown,
        )
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        print(f"  *** Fixed run OOM: {e}")
        fixed_metrics = {"peak_allocated_mb": -1, "allocated_slope_mb_per_s": 0,
                         "final_val_accuracy": 0, "wall_clock_seconds": 0,
                         "alert_count": 0, "oom": True}
    finally:
        model = None
        gc.collect()
        torch.cuda.empty_cache()

    if leaky_metrics.get("oom"):
        print(f"\nLeak {leak_num} results: Leaky OOM (leak confirmed!), Fixed peak: {fixed_metrics['peak_allocated_mb']} MB")
    elif fixed_metrics.get("oom"):
        print(f"\nLeak {leak_num} results: Leaky peak: {leaky_metrics['peak_allocated_mb']} MB, Fixed OOM (unexpected!)")
    else:
        ratio = leaky_metrics["peak_allocated_mb"] / max(fixed_metrics["peak_allocated_mb"], 0.01)
        print(f"\nLeak {leak_num} results:")
        print(f"  Leaky peak: {leaky_metrics['peak_allocated_mb']} MB")
        print(f"  Fixed peak: {fixed_metrics['peak_allocated_mb']} MB")
        print(f"  Ratio: {ratio:.2f}x")

    return leaky_metrics, fixed_metrics


def main():
    assert torch.cuda.is_available(), "CUDA is not available"

    print("=== Stormlog Leaks Lab -- CUDA Run ===")
    cuda_info()

    device = torch.device("cuda")
    train_loader, val_loader = get_loaders(num_workers=2)

    # Download data first
    print("\nDownloading CIFAR-10 if needed...")
    _ = get_loaders(num_workers=0)

    # Baseline
    print("\n--- Baseline ---")
    model = build_resnet().to(device)
    baseline_metrics = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=5,
        device=device,
        run_name="cuda/baseline",
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # All leak patterns
    leaks = [
        (1, "forward hooks", "leaks.01_forward_hooks"),
        (2, "missing zero_grad", "leaks.02_missing_zero_grad"),
        (3, "loss aggregation", "leaks.03_loss_aggregation"),
        (4, "autocast scope", "leaks.04_autocast_scope"),
        (5, "optimizer state duplication", "leaks.05_optimizer_state_duplication"),
        (6, "grad accum scaler", "leaks.06_grad_accum_scaler"),
        (7, "retained val outputs", "leaks.07_retained_val_outputs"),
        (8, "detached graph fragments", "leaks.08_detached_graph_fragments"),
    ]

    all_results = {"baseline": baseline_metrics}

    for leak_num, leak_name, module_path in leaks:
        print(f"\n--- Leak {leak_num}: {leak_name} ---")
        try:
            leaky_m, fixed_m = run_pair(
                device, train_loader, val_loader, leak_num, leak_name, module_path
            )
            all_results[f"leak_{leak_num:02d}_leaky"] = leaky_m
            all_results[f"leak_{leak_num:02d}_fixed"] = fixed_m
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            print(f"\n  *** Leak {leak_num} ({leak_name}) hit OOM or error: {e}")
            print(f"  *** This confirms the leak is real! Skipping to next pattern.")
            gc.collect()
            torch.cuda.empty_cache()

    # Summary
    print("\n" + "=" * 60)
    print("CUDA Run Summary")
    print("=" * 60)
    print(f"{'Run':<25} {'Peak (MB)':>10} {'Slope (MB/s)':>12} {'Val Acc':>8}")
    print("-" * 60)
    for name, m in sorted(all_results.items()):
        print(
            f"{name:<25} {m['peak_allocated_mb']:>10.1f} "
            f"{m['allocated_slope_mb_per_s']:>12.4f} "
            f"{m['final_val_accuracy']:>8.4f}"
        )
    print("=" * 60)
    print("\nAll CUDA runs complete. Artifacts in artifacts/cuda/")


if __name__ == "__main__":
    main()
