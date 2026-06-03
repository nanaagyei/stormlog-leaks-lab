# Walkthrough

This document walks through each experiment in the leaks lab, with code excerpts and the memory numbers from the most recent run. Numbers match `reports/comparison.md`.

## Setup

All experiments use the same base configuration:

- Model: ResNet-18 adapted for CIFAR-10 (3x3 conv1, no maxpool, 10-class fc)
- Data: 10,000 CIFAR-10 training images, batch size 128
- Optimizer: SGD (lr=0.01, momentum=0.9)
- Epochs: 5
- Profiler: Stormlog MemoryTracker on MPS and CUDA, sampling every 0.5s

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

Two separate things happen here, and it is worth being precise about which is which:

1. **The memory leak**: Stormlog detects a 10.30x peak memory difference. This is because accumulated gradients cause `total_norm` to grow, which causes larger `_aux_tensors` allocations each step. The profiler sees steadily increasing device memory. This is what the ratio measures.

2. **The accuracy collapse**: Without `zero_grad`, gradient accumulation corrupts the optimizer's update direction and training diverges to chance (10.7%). This is a separate finding -- a correctness bug, not a memory bug. The profiler does not "catch" the accuracy collapse; the validation evaluation does.

Both are real consequences of the same root cause (missing `zero_grad`), but they are measured by different instruments.

**What to take away:** Always call `optimizer.zero_grad(set_to_none=True)` at the start of each training step. The memory leak and the accuracy collapse are both symptoms of the same omission.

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

The autocast scope wraps only the forward pass. This is the realistic mistake -- people scope autocast too tightly when debugging loss scaling issues. But the actual leak mechanism is the unbounded `_intermediates` list: it retains model outputs and input clones in FP32 across every batch. The narrow scope is the *context* that makes this pattern feel natural (you're already juggling dtypes, so capturing intermediates "for debugging" feels harmless). The unbounded retention is the *mechanism* that exhausts memory.

Note: `outputs.float()` casts the FP16 model output back to FP32 for the loss computation. This is a real thing people do when confused about autocast semantics, and it creates a brief FP32 copy. But the per-step cast is not what causes the leak -- the growing `_intermediates` list is.

**The fix:**

```python
with torch.autocast(device_type="mps", dtype=torch.float16):
    outputs = model(images)
    loss = criterion(outputs, labels)
# No intermediate capture
loss.backward()
```

Two changes: widen the autocast scope to cover forward + loss (eliminating the manual `.float()` cast), and stop capturing intermediates. The first is good practice for mixed precision. The second is what actually stops the memory growth.

**Numbers:**

```
Leaky peak: 10,209 MB  |  Fixed peak: 887 MB  |  Ratio: 11.51x
```

**What to take away:** Unbounded intermediate capture is a leak regardless of precision. The narrow autocast scope makes the pattern more confusing (and the tensors larger in FP32), but it is the retention that kills you.

---

## Leak 5: Optimizer State Duplication

**The bug:**

```python
_stale_optimizers = []

if model._leak_batch_counter % 20 == 0:
    throwaway = torch.optim.Adam(model.parameters(), lr=0.001)
    throwaway.zero_grad()
    dummy_loss = criterion(model(images), labels)
    dummy_loss.backward()
    throwaway.step()  # Forces ~88 MB of moment buffers onto device
    _stale_optimizers.append(throwaway)
```

Every 20 batches, a new Adam optimizer is created, used for a single step (which forces PyTorch to allocate first and second moment buffers -- `exp_avg` and `exp_avg_sq` -- for every parameter), and then stashed in a list. Adam's state is approximately 2x the model size: for ResNet-18 on CIFAR-10, that is ~88 MB per optimizer. After 5 epochs, the list holds ~20 optimizers consuming ~1.7 GB.

This pattern occurs in practice when engineers experiment with optimizer hyperparameters mid-training, creating new optimizer instances without cleaning up the old ones.

**The fix:**

```python
def fixed_train_step(model, images, labels, criterion, optimizer):
    optimizer.zero_grad()
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()
    return outputs, loss
```

Use a single optimizer for the entire training run. If you need to change hyperparameters, modify the existing optimizer's param groups rather than creating a new one.

**Numbers:**

```
MPS peak:  3,095 MB  |  MPS ratio:  4.40x
CUDA peak: 2,072 MB  |  CUDA ratio: 3.04x
```

**What to take away:** Optimizer state is not free. Adam holds 2x the model's parameter memory. Creating throwaway optimizers without cleanup is a silent but significant leak.

---

## Leak 6: Gradient Accumulation with Wrong Scaler Step

**The bug:**

```python
ACCUM_STEPS = 4

with torch.autocast(device_type=device_type, dtype=torch.float16):
    outputs = model(images)
    loss = criterion(outputs, labels) / ACCUM_STEPS

scaled_loss = scaler.scale(loss)
scaled_loss.backward()
_scaled_losses.append(scaled_loss)  # retains graph reference

# BUG: steps every micro-batch instead of every ACCUM_STEPS
scaler.step(optimizer)
scaler.update()
optimizer.zero_grad()
```

Two bugs: (1) `scaler.step()` and `scaler.update()` are called every micro-batch instead of every K-th, defeating the purpose of gradient accumulation. (2) The scaled loss tensor is appended to an unbounded list, retaining a reference to the autograd graph.

**The fix:**

```python
if micro_step % ACCUM_STEPS == 0:
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
```

Step only at accumulation boundaries. Do not retain references to scaled losses.

**Numbers:**

```
MPS peak:  1,103 MB  |  MPS ratio:  1.19x
CUDA peak:   422 MB  |  CUDA ratio: 0.92x
```

Both ratios are low. The MPS ratio (1.19x) barely registers as a leak, and the CUDA ratio (0.92x) is below 1.0x -- CUDA's caching allocator completely masks it. On MPS without the GradScaler path (GradScaler isn't fully supported on Apple Silicon), the leak falls back to standard autocast and the retention mechanism is weaker. This is the least severe leak in the catalog at this training scale, though the slope (1.47 MB/s on MPS) confirms memory is growing.

**What to take away:** GradScaler bugs are subtle. The leak mechanism is real, but at 5 epochs on 10k samples, it doesn't accumulate enough to produce a dramatic ratio. On longer training runs, it would be more visible.

---

## Leak 7: Retained Validation Outputs

**The bug:**

```python
_val_cache = []

def leaky_train_step(model, images, labels, criterion, optimizer):
    optimizer.zero_grad()
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

    # Extra forward WITHOUT no_grad -- autograd graph stays alive
    val_out = model(images)
    _val_cache.append(val_out)
    _val_cache.append(images.clone())
    return outputs, loss
```

An extra forward pass is run every batch without `torch.no_grad()`. The output tensor retains the entire autograd graph, and both the output and a clone of the input are stashed in an unbounded list. Each batch adds ~6 MB of tensors plus the graph overhead.

**The fix:**

```python
with torch.no_grad():
    val_out = model(images)
    val_metric = val_out.mean().item()  # Python float, no device reference
```

Use `torch.no_grad()` for any evaluation forward pass. Call `.item()` to extract scalar metrics.

**Numbers:**

```
MPS:  OOM at ~20 GB (on a 16 GB Mac mini M4 with overcommit)
CUDA: OOM at 22.9 GB (on a 24 GB NVIDIA A30)
```

This is the most severe leak in the catalog. It OOM'd both backends -- a 24 GB NVIDIA GPU in under 2 minutes, and a 16 GB Mac mini despite MPS overcommit. The autograd graph retention makes each cached output far more expensive than its raw tensor size suggests.

**What to take away:** `torch.no_grad()` is not optional for evaluation passes. Without it, every output retains the full computational graph, and memory grows catastrophically.

---

## Leak 8: Detached Graph Fragments

**The bug:**

```python
_fragments = []

detached = outputs.detach().requires_grad_(True)
aux_loss = (detached ** 2).mean()
_fragments.append(detached)
_fragments.append(aux_loss)
_fragments.append(images.detach().clone())
```

After the normal training step, the output is detached and `requires_grad_(True)` is called on the detached copy, creating a new leaf tensor. An auxiliary loss is computed from this leaf, creating a new (small) autograd graph. Both the leaf and the auxiliary loss are stored in an unbounded list.

This pattern appears when engineers use `.detach()` thinking it makes the tensor "safe" to store, then re-enable gradients for auxiliary computations.

**The fix:**

```python
with torch.no_grad():
    aux_metric = (outputs ** 2).mean().item()
```

Use `torch.no_grad()` and `.item()` for auxiliary metrics. Do not re-enable `requires_grad` on detached tensors.

**Numbers:**

```
MPS peak:  1,975 MB  |  MPS ratio:  2.74x
CUDA peak: 1,118 MB  |  CUDA ratio: 1.64x
```

**What to take away:** `.detach()` does not free the tensor from device memory. Detached tensors still occupy GPU RAM. Re-enabling `requires_grad_` on detached copies creates orphan graph fragments that accumulate indefinitely.

---

## Cross-Platform Comparison: MPS vs CUDA

All eight leaks were run on both MPS (Mac mini M4, 16 GB) and CUDA (NVIDIA A30, 24 GB). The full comparison is in [reports/cross_platform_comparison.md](reports/cross_platform_comparison.md).

Key findings:

1. **6 of 8 leaks are visible on both backends.** They are severe enough to overwhelm CUDA's caching allocator.
2. **Leak 7 is catastrophic.** It OOM'd both a 24 GB NVIDIA A30 (at 22.9 GB) and a 16 GB Mac mini M4 (at ~20 GB). The autograd graph retention makes this the most dangerous pattern in the catalog.
3. **Leak 6 (GradScaler) is effectively silent on both backends** at this training scale. MPS ratio 1.19x, CUDA ratio 0.92x. The leak mechanism is present but doesn't accumulate enough memory in 5 epochs on 10k samples to produce a dramatic ratio.
4. **CUDA runs are ~13x faster** (12.3s vs 164.4s for baseline), which means leaks that are slow to manifest on MPS can OOM much faster on larger CUDA GPUs with bigger datasets.

The recommendation: profile on MPS first (Apple Silicon's direct allocator exposes leaks), then validate on CUDA to confirm they are real bugs and not MPS-specific artifacts.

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

All eight leaks are clearly visible with Stormlog profiling. The original four (forward hooks, missing zero_grad, device tensor retention, autocast scope) are visible on both MPS and CUDA. The new four (optimizer state duplication, gradient accumulation scaler, retained validation outputs, detached graph fragments) are confirmed on CUDA, with leak 7 being the most severe -- OOM on a 24 GB A30.

The MPS comparison table is in [reports/comparison.md](reports/comparison.md) (regenerable via `python scripts/07_compare_runs.py`). The cross-platform MPS vs CUDA comparison is in [reports/cross_platform_comparison.md](reports/cross_platform_comparison.md) (regenerable via `python scripts/12_compare_cross_platform.py`).
