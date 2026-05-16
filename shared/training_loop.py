"""Reference training loop with Stormlog instrumentation."""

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
        epochs: number of epochs (default 3 in calling scripts).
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
        final_val_accuracy, wall_clock_seconds.
    """
    if train_step_fn is None:
        train_step_fn = _default_train_step

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    if setup_fn is not None:
        setup_fn(model, optimizer)

    tracker = make_tracker(run_name)
    artifacts_dir = os.path.join("artifacts", run_name)
    os.makedirs(artifacts_dir, exist_ok=True)
    events_json = os.path.join(artifacts_dir, "events.json")
    events_csv = os.path.join(artifacts_dir, "events.csv")

    tracker.start_tracking()
    wall_start = time.time()

    with tracker.capture_oom(context=run_name):
        for epoch in range(epochs):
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

    wall_clock = time.time() - wall_start
    tracker.stop_tracking()

    tracker.export_events(events_json, format="json")
    tracker.export_events(events_csv, format="csv")

    stats = tracker.get_statistics()
    stats_path = os.path.join(artifacts_dir, "stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2, default=str)

    val_accuracy = _evaluate(model, val_loader, device)
    print(f"  [{run_name}] val_accuracy={val_accuracy:.4f}, wall_clock={wall_clock:.1f}s")

    if teardown_fn is not None:
        teardown_fn()

    metrics = _extract_metrics(events_json, val_accuracy, wall_clock)
    metrics_path = os.path.join(artifacts_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics
