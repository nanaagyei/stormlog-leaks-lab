# Walkthrough

This document walks through each experiment in the leaks lab, with code excerpts and the memory numbers from the most recent run. Numbers match `reports/comparison.md`.

## Setup

All experiments use the same base configuration:

- Model: ResNet-18 adapted for CIFAR-10 (3x3 conv1, no maxpool, 10-class fc)
- Data: 10,000 CIFAR-10 training images, batch size 128
- Optimizer: SGD (lr=0.01, momentum=0.9)
- Epochs: 5
- Profiler: Stormlog MemoryTracker on MPS, sampling every 0.5s

The reduced training set (10k vs 50k) keeps total wall clock under 15 minutes while still giving leaks enough steps to be clearly visible in the memory profile.

### Stormlog instrumentation

Every run uses the same instrumentation stack:

- **Phase tracking**: Each epoch and the validation pass are wrapped in `tracker.phase()` calls. This attributes memory to specific workload stages in the exported telemetry. You can see these as `phase_enter`/`phase_exit` events in the JSON export (12 phase transitions per run: 5 epochs + 1 validation, enter + exit each).

- **Alert callbacks**: An `AlertRecorder` is attached to the tracker. It captures fragmentation and large-allocation warnings in real time, suppressing console output after the first few to avoid noise. The full alert log is saved to `artifacts/{run}/alerts.json`.

- **Memory timelines**: After each run, a PNG timeline plot is generated from `tracker.get_memory_timeline()` and saved to `artifacts/{run}/timeline.png`. These show the memory allocation curve over time -- flat for clean runs, rising for leaks.

- **OOM flight recorder**: Enabled on all runs. If an OOM occurs, the recorder dumps the last N events to `artifacts/{run}/oom/` for post-mortem analysis.

## Baseline

The clean training loop runs 5 epochs with the standard step: `zero_grad -> forward -> loss -> backward -> step`. No hooks, no logging, no autocast.

```
Peak allocated: 704 MB
Slope: 0.06 MB/s
Val accuracy: 46.8%
Wall clock: 164s
Alerts: 333 (mostly fragmentation warnings, normal for MPS)
```

This is the reference. Every fixed run should land close to this peak, and every leaky run should exceed it. The baseline alert count is high because MPS reports high fragmentation by design (reserved >> allocated). This is not a leak -- it is how the MPS allocator works.

---

## Leak 1: Forward Hook Activations

**The bug:**

```python
activation_store = []

def _leaky_hook(module, input, output):
    activation_store.append(output.detach())
```

A forward hook on `model.layer4` appends the activation tensor to a growing list. The call to `.detach()` disconnects the tensor from the autograd graph, but it does not move the tensor off the device. Each batch adds a `[128, 512, 4, 4]` tensor (4 MB) to MPS memory. After 390 batches across 5 epochs, that is roughly 1.5 GB of activations sitting in a Python list.

**The fix:**

```python
activation_store = collections.deque(maxlen=1)

def _fixed_hook(module, input, output):
    activation_store.append(output.detach().cpu())
```

Three changes: bounded buffer (`deque(maxlen=1)`), move to CPU (`.cpu()`), and remove the hook handle after training. Any one of these would prevent the leak.

**Numbers:**

```
Leaky peak: 11,612 MB  |  Fixed peak: 713 MB  |  Ratio: 16.29x
```

**What to take away:** `tensor.detach()` does not move the tensor off the device. If you are storing activations for debugging or analysis, always call `.cpu()` and use a bounded buffer.

---

## Leak 2: Missing zero_grad

**The bug:**

```python
def leaky_train_step(model, images, labels, criterion, optimizer):
    # no zero_grad
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    # store gradient-proportional tensors on device
    total_norm = sum(p.grad.data.norm(2).item() for p in model.parameters() if p.grad is not None)
    _aux_tensors.append(images.new_zeros(int(total_norm * 10), 512))
    optimizer.step()
```

Without `zero_grad`, gradients accumulate across batches. The gradient buffers themselves are fixed-size on MPS, but real-world code that inspects or logs gradients (computing norms, storing snapshots) creates new device tensors proportional to the accumulated values. These references pile up.

**The fix:**

```python
optimizer.zero_grad(set_to_none=True)
```

One line at the start of each step. `set_to_none=True` is preferred over the default `set_to_none=False` because it actually frees the gradient buffers rather than zeroing them in-place.

**Numbers:**

```
Leaky peak: 7,266 MB  |  Fixed peak: 706 MB  |  Ratio: 10.30x
Fixed val accuracy: 51.0%  |  Leaky val accuracy: 10.7% (diverged)
```

The leaky run not only wastes memory, it also diverges to chance accuracy because the accumulated gradients corrupt the update direction.

**What to take away:** Always call `optimizer.zero_grad(set_to_none=True)` at the start of each training step.

---

## Leak 3: Device Tensor Retention

**The bug:**

```python
_epoch_outputs = []

def leaky_train_step(model, images, labels, criterion, optimizer):
    ...
    _epoch_outputs.append(outputs.detach().clone())
    _epoch_outputs.append(images.detach().clone())  # 1.5 MB each
```

A common pattern: "I will store per-batch outputs on the device and compute epoch-level metrics at the end." Each retained tensor stays in MPS memory. After hundreds of batches, the accumulated cost is significant.

**The fix:**

```python
running_loss += loss.item()  # Python float, no device reference
```

Call `.item()` to convert scalars to Python floats. Call `.cpu()` if you need the full tensor. Compute metrics inline and store only the result.

**Numbers:**

```
Leaky peak: 1,904 MB  |  Fixed peak: 730 MB  |  Ratio: 2.61x
```

**What to take away:** If you remember nothing else from this repo, remember this one. Every device tensor you keep alive costs memory proportional to its size times the number of batches.

---

## Leak 4: Autocast Scope

**The bug:**

```python
with torch.autocast(device_type="mps", dtype=torch.float16):
    outputs = model(images)

# Outside autocast: FP32
loss = criterion(outputs.float(), labels)
_intermediates.append(outputs.detach())
_intermediates.append(images.detach().clone())
```

The autocast scope wraps only the forward pass. Intermediates captured outside the scope are in FP32. The combination of FP16 copies inside the scope and FP32 copies outside both stay in memory.

**The fix:**

```python
with torch.autocast(device_type="mps", dtype=torch.float16):
    outputs = model(images)
    loss = criterion(outputs, labels)
# No intermediate capture
loss.backward()
```

Wrap the entire forward + loss computation in a single autocast scope. Do not capture intermediates outside the scope.

**Numbers:**

```
Leaky peak: 10,209 MB  |  Fixed peak: 887 MB  |  Ratio: 11.51x
```

**What to take away:** When using mixed precision, make sure the autocast scope covers everything from forward through loss computation. Capturing intermediates outside the scope defeats the purpose.

---

## Exploring results with Stormlog

### Timeline PNGs

Every run generates a `timeline.png` in its artifacts directory. Compare any leaky/fixed pair side-by-side to see the memory curve:

```
artifacts/leak_01_leaky/timeline.png  # Rising curve
artifacts/leak_01_fixed/timeline.png  # Flat curve
```

### Phase tracking in the telemetry

The exported `events.json` contains `phase_enter` and `phase_exit` events for each epoch and the validation pass. These appear in the Telemetry Summary table of `reports/comparison.md` (12 phase transitions per run: 5 epochs + 1 validation, enter + exit each).

### Using the Stormlog TUI

For interactive exploration, launch the TUI and load a run's telemetry:

```bash
stormlog
```

1. Navigate to the **Diagnostics** tab.
2. Enter the path to a run's events file: `artifacts/leak_01_leaky/events.json`
3. Load the session and explore the timeline, phase paths, and memory statistics.

The TUI shows phase paths with `(likely)` markers for suspected leak periods, and lets you compare sessions visually.

### Using gpumemprof analyze

For a text report with optional visualizations:

```bash
gpumemprof analyze artifacts/leak_01_leaky/events.json --format txt
gpumemprof analyze artifacts/leak_01_leaky/events.json --format txt --visualization --plot-dir ./plots
```

The `analyze` command produces sections for `critical_issues`, `high_impact_insights`, and `gap_analysis` -- Stormlog's built-in leak detection heuristics.

---

## Summary

All four leaks were clearly visible on MPS with Stormlog profiling. The smallest ratio was 2.61x (device tensor retention) and the largest was 16.29x (forward hooks). Every fixed run landed within 8 percentage points of the baseline accuracy, confirming the fixes do not degrade model quality.

The full comparison table is in [reports/comparison.md](reports/comparison.md).
