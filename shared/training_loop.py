"""Reference training loop with Stormlog instrumentation.

Uses phase tracking for epoch/batch attribution, MemoryVisualizer for
PNG timeline generation, and alert callbacks for real-time threshold warnings.
"""

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from shared.tracking import make_tracker


def _default_train_step(model, images, labels, criterion, optimizer):
    """Clean training step: zero_grad -> forward -> loss -> backward -> step."""
    optimizer.zero_grad(set_to_none=True)
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()
    return outputs, loss


def _evaluate(model, val_loader, device):
    """Return validation accuracy as a fraction in [0, 1]."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return correct / total


def _fallback_export(tracker, json_path, csv_path):
    """Export events manually when tracker.export_events() hits validation errors.

    This happens on MPS when leaky runs push device_used_bytes beyond
    device_total_bytes (unified memory overcommit).
    """
    import csv as csv_mod

    events = tracker.get_events()
    records = []
    for ev in events:
        record = {}
        for attr in [
            "timestamp", "event_type", "session_id", "device_id",
            "memory_allocated", "memory_reserved", "memory_change",
            "active_memory", "inactive_memory",
            "device_used", "device_free", "device_total",
            "context", "backend", "job_id", "rank", "local_rank", "world_size",
        ]:
            val = getattr(ev, attr, None)
            record[attr] = val
        # Map to telemetry schema field names for consistency with _extract_metrics
        record["timestamp_ns"] = int(record.pop("timestamp", 0) * 1e9)
        record["allocator_allocated_bytes"] = record.pop("memory_allocated", 0)
        record["allocator_reserved_bytes"] = record.pop("memory_reserved", 0)
        record["allocator_change_bytes"] = record.pop("memory_change", 0)
        record["device_used_bytes"] = record.pop("device_used", 0)
        record["device_free_bytes"] = record.pop("device_free", 0)
        record["device_total_bytes"] = record.pop("device_total", 0)
        records.append(record)

    with open(json_path, "w") as f:
        json.dump(records, f, indent=2, default=str)

    if records:
        with open(csv_path, "w", newline="") as f:
            writer = csv_mod.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)


def _generate_visualization(tracker, artifacts_dir, run_name):
    """Generate PNG memory timeline from tracker data."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        timeline = tracker.get_memory_timeline()
        timestamps = timeline.get("timestamps", [])
        allocated = timeline.get("allocated", [])

        if len(timestamps) < 2:
            print(f"  [{run_name}] timeline skipped: not enough samples ({len(timestamps)})")
            return

        # Convert to relative seconds and MB
        t0 = timestamps[0]
        t_sec = [t - t0 for t in timestamps]
        alloc_mb = [a / (1024 * 1024) for a in allocated]

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(t_sec, alloc_mb, linewidth=1.5, color="#2563eb")
        ax.fill_between(t_sec, alloc_mb, alpha=0.15, color="#2563eb")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Allocated Memory (MB)")
        ax.set_title(f"Memory Timeline: {run_name}")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        png_path = os.path.join(artifacts_dir, "timeline.png")
        fig.savefig(png_path, dpi=150)
        plt.close(fig)
        print(f"  [{run_name}] timeline saved to {png_path}")
    except ImportError:
        print(f"  [{run_name}] timeline skipped: matplotlib not installed")
    except Exception as e:
        print(f"  [{run_name}] timeline generation skipped: {e}")


def _extract_metrics(events_path: str, val_accuracy: float, wall_clock: float):
    """Parse exported events JSON and compute summary metrics."""
    with open(events_path) as f:
        events = json.load(f)

    allocated_bytes = []
    timestamps = []
    for ev in events:
        # stormlog v0.3+ uses flat top-level keys, not nested payload
        alloc = ev.get("allocator_allocated_bytes")
        if alloc is not None:
            allocated_bytes.append(alloc)
            timestamps.append(ev.get("timestamp_ns", 0))

    if not allocated_bytes:
        return {
            "peak_allocated_mb": 0.0,
            "allocated_slope_mb_per_s": 0.0,
            "final_val_accuracy": val_accuracy,
            "wall_clock_seconds": wall_clock,
        }

    allocated_mb = [b / (1024 * 1024) for b in allocated_bytes]
    peak_mb = max(allocated_mb)

    slope = 0.0
    if len(timestamps) >= 2:
        t_sec = [(t - timestamps[0]) / 1e9 for t in timestamps]
        if t_sec[-1] > 0:
            coeffs = np.polyfit(t_sec, allocated_mb, 1)
            slope = float(coeffs[0])

    return {
        "peak_allocated_mb": round(peak_mb, 2),
        "allocated_slope_mb_per_s": round(slope, 4),
        "final_val_accuracy": round(val_accuracy, 4),
        "wall_clock_seconds": round(wall_clock, 2),
    }


def train(
    model,
    train_loader,
    val_loader,
    epochs,
    device,
    run_name,
    train_step_fn=None,
    setup_fn=None,
    teardown_fn=None,
):
    """Run training with Stormlog profiling.

    Args:
        model: the model to train (already on device).
        train_loader: training DataLoader.
        val_loader: validation DataLoader.
        epochs: number of epochs.
        device: torch device.
        run_name: identifier for this run (used for artifact paths).
        train_step_fn: optional callable(model, images, labels, criterion, optimizer)
                       that returns (outputs, loss). Defaults to the clean step.
        setup_fn: optional callable(model, optimizer) run before training starts.
                  Used by leaks to install hooks, etc.
        teardown_fn: optional callable() run after training ends.
                     Used by leaks to remove hooks, etc.

    Returns:
        dict with peak_allocated_mb, allocated_slope_mb_per_s,
        final_val_accuracy, wall_clock_seconds, alert_count.
    """
    if train_step_fn is None:
        train_step_fn = _default_train_step

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    if setup_fn is not None:
        setup_fn(model, optimizer)

    device_str = device.type if hasattr(device, "type") else str(device)
    tracker, alert_recorder = make_tracker(run_name, device=device_str)
    artifacts_dir = os.path.join("artifacts", run_name)
    os.makedirs(artifacts_dir, exist_ok=True)
    events_json = os.path.join(artifacts_dir, "events.json")
    events_csv = os.path.join(artifacts_dir, "events.csv")

    tracker.start_tracking()
    wall_start = time.time()

    with tracker.capture_oom(context=run_name):
        for epoch in range(epochs):
            # Phase: epoch boundary for Stormlog telemetry attribution
            with tracker.phase(f"epoch_{epoch+1}", metadata={"epoch": epoch + 1}):
                model.train()
                running_loss = 0.0
                correct = 0
                total = 0

                for batch_idx, (images, labels) in enumerate(train_loader):
                    images, labels = images.to(device), labels.to(device)
                    outputs, loss = train_step_fn(
                        model, images, labels, criterion, optimizer
                    )
                    running_loss += loss.item()
                    _, predicted = outputs.detach().max(1)
                    total += labels.size(0)
                    correct += predicted.eq(labels).sum().item()

                train_acc = correct / total
                avg_loss = running_loss / (batch_idx + 1)
                print(
                    f"  [{run_name}] epoch {epoch+1}/{epochs}: "
                    f"loss={avg_loss:.3f}, train_acc={train_acc:.3f}"
                )

        # Phase: validation
        with tracker.phase("validation"):
            val_accuracy = _evaluate(model, val_loader, device)

    wall_clock = time.time() - wall_start
    tracker.stop_tracking()

    # Export telemetry artifacts.
    # On MPS, leaky runs can push device_used_bytes beyond device_total_bytes
    # (unified memory allows overcommit). Stormlog's validation rejects this,
    # so we fall back to manual export from get_events() if export_events fails.
    try:
        tracker.export_events(events_json, format="json")
        tracker.export_events(events_csv, format="csv")
    except ValueError as e:
        print(f"  [{run_name}] export_events failed ({e}), using fallback export")
        _fallback_export(tracker, events_json, events_csv)

    stats = tracker.get_statistics()
    stats_path = os.path.join(artifacts_dir, "stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2, default=str)

    # Export alert history
    alerts_path = os.path.join(artifacts_dir, "alerts.json")
    with open(alerts_path, "w") as f:
        json.dump(alert_recorder.alerts, f, indent=2, default=str)

    # Generate PNG memory timeline
    _generate_visualization(tracker, artifacts_dir, run_name)

    print(
        f"  [{run_name}] val_accuracy={val_accuracy:.4f}, "
        f"wall_clock={wall_clock:.1f}s, alerts={len(alert_recorder.alerts)}"
    )
    print(f"  [{run_name}] {alert_recorder.summary()}")

    if teardown_fn is not None:
        teardown_fn()

    metrics = _extract_metrics(events_json, val_accuracy, wall_clock)
    metrics["alert_count"] = len(alert_recorder.alerts)
    metrics_path = os.path.join(artifacts_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics
