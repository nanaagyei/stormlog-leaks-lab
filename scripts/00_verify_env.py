"""Verify that the environment is correctly set up for the leaks lab."""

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

    # Smoke test: MemoryTracker can be instantiated for MPS
    tracker = stormlog.MemoryTracker(device="mps", sampling_interval=1.0)
    tracker.start_tracking()
    _ = torch.randn(100, 100, device="mps")
    tracker.stop_tracking()
    events = tracker.get_events()
    print(f"  MemoryTracker smoke test: captured {len(events)} events")

    print("All checks passed.")


if __name__ == "__main__":
    main()
