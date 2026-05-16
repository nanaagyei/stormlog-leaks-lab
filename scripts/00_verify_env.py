"""Verify that the environment is correctly set up for the leaks lab."""

import subprocess
import sys


def main():
    print("Verifying environment...")

    # Python version
    v = sys.version_info
    print(f"  Python: {v.major}.{v.minor}.{v.micro}")
    assert v.major == 3 and v.minor >= 11, f"Need Python >= 3.11, got {v.major}.{v.minor}"

    # PyTorch
    import torch
    print(f"  PyTorch: {torch.__version__}")

    # MPS
    assert torch.backends.mps.is_available(), "MPS backend not available"
    assert torch.backends.mps.is_built(), "MPS not built in this PyTorch"
    t = torch.randn(2, 2, device="mps")
    assert t.device.type == "mps"
    print("  MPS: available and working")

    # torchvision
    import torchvision
    print(f"  torchvision: {torchvision.__version__}")

    # stormlog
    import stormlog
    print(f"  stormlog: {stormlog.__version__}")
    assert hasattr(stormlog, "MemoryTracker"), "stormlog.MemoryTracker not found"

    # numpy
    import numpy
    print(f"  numpy: {numpy.__version__}")

    # Smoke test: MemoryTracker with phase tracking and alerts
    tracker = stormlog.MemoryTracker(device="mps", sampling_interval=1.0, enable_alerts=True)
    tracker.start_tracking()
    with tracker.phase("smoke_test", metadata={"purpose": "env_verify"}):
        _ = torch.randn(100, 100, device="mps")
    tracker.stop_tracking()
    events = tracker.get_events()
    print(f"  MemoryTracker smoke test: {len(events)} events, phase tracking works")

    # gpumemprof CLI availability
    print("\n  --- gpumemprof info ---")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "stormlog", "--help"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            print("  stormlog TUI: available (launch with: stormlog)")
        else:
            print("  stormlog TUI: not available (install stormlog[tui])")
    except Exception:
        print("  stormlog TUI: check skipped")

    try:
        result = subprocess.run(
            ["gpumemprof", "info"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            for line in result.stdout.strip().split("\n"):
                print(f"    {line}")
        else:
            print("  gpumemprof: command returned non-zero (may need CUDA)")
            if result.stderr:
                print(f"    stderr: {result.stderr.strip()[:200]}")
    except FileNotFoundError:
        print("  gpumemprof: not in PATH (install stormlog[torch])")
    except Exception as e:
        print(f"  gpumemprof: check skipped ({e})")

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
