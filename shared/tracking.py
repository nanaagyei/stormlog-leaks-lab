"""Stormlog MemoryTracker configuration for the leaks lab."""

import os
import stormlog


def make_tracker(run_name: str) -> stormlog.MemoryTracker:
    """Return a configured MemoryTracker for MPS profiling.

    Args:
        run_name: identifies the run (e.g. 'baseline', 'leak_01_leaky').
                  Used for OOM dump directory naming.
    """
    oom_dir = os.path.join("artifacts", run_name, "oom")
    os.makedirs(oom_dir, exist_ok=True)

    tracker = stormlog.MemoryTracker(
        device="mps",
        sampling_interval=0.5,
        enable_alerts=True,
        enable_oom_flight_recorder=True,
        oom_dump_dir=oom_dir,
    )
    tracker.set_threshold("memory_warning_percent", 70.0)
    tracker.set_threshold("memory_critical_percent", 85.0)
    return tracker
