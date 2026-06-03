"""Stormlog MemoryTracker configuration for the leaks lab."""

import os
import time

import stormlog


class AlertRecorder:
    """Records memory threshold alerts during training.

    Attached to the MemoryTracker via add_alert_callback(). Captures
    warning and critical alerts with timestamps so they can be logged
    and exported alongside the run artifacts.
    """

    def __init__(self, run_name: str):
        self.run_name = run_name
        self.alerts = []

    def __call__(self, alert):
        """Callback invoked by MemoryTracker when a threshold is crossed."""
        context = getattr(alert, "context", str(alert))
        alloc_mb = getattr(alert, "memory_allocated", 0) / (1024 * 1024)
        entry = {
            "timestamp": time.time(),
            "run_name": self.run_name,
            "event_type": getattr(alert, "event_type", "unknown"),
            "context": context,
            "allocated_mb": round(alloc_mb, 1),
        }
        self.alerts.append(entry)
        # Only print the first few alerts to avoid flooding the console
        if len(self.alerts) <= 3:
            print(f"  [{self.run_name}] ALERT: {context} ({alloc_mb:.0f} MB allocated)")
        elif len(self.alerts) == 4:
            print(f"  [{self.run_name}] (further alerts suppressed, will report total at end)")

    def summary(self) -> str:
        if not self.alerts:
            return "No memory alerts triggered."
        return f"{len(self.alerts)} alert(s) triggered during {self.run_name}."


def make_tracker(run_name: str, device: str = "mps"):
    """Return (tracker, alert_recorder) configured for GPU profiling.

    Args:
        run_name: identifies the run (e.g. 'baseline', 'leak_01_leaky').
                  Used for OOM dump directory naming and alert logging.
        device: device type string ('mps' or 'cuda'). Defaults to 'mps'
                for backward compatibility.

    Returns:
        Tuple of (MemoryTracker, AlertRecorder).
    """
    oom_dir = os.path.join("artifacts", run_name, "oom")
    os.makedirs(oom_dir, exist_ok=True)

    tracker = stormlog.MemoryTracker(
        device=device,
        sampling_interval=0.5,
        enable_alerts=True,
        enable_oom_flight_recorder=True,
        oom_dump_dir=oom_dir,
    )
    # MPS unified memory reports high fragmentation by default, so we set
    # generous thresholds to avoid alert spam while still catching real leaks.
    tracker.set_threshold("memory_warning_percent", 85.0)
    tracker.set_threshold("memory_critical_percent", 95.0)

    alert_recorder = AlertRecorder(run_name)
    tracker.add_alert_callback(alert_recorder)

    return tracker, alert_recorder
