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

## Baseline

The clean training loop runs 5 epochs with the standard step: `zero_grad -> forward -> loss -> backward -> step`. No hooks, no logging, no autocast.

```
Peak allocated: 686.5 MB
Slope: 0.27 MB/s
Val accuracy: 53.4%
Wall clock: 80.5s
```

This is the reference. Every fixed run should land close to this peak, and every leaky run should exceed it.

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
Leaky peak: 9,482 MB  |  Fixed peak: 704 MB  |  Ratio: 13.47x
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
Leaky peak: 8,337 MB  |  Fixed peak: 706 MB  |  Ratio: 11.81x
Fixed val accuracy: 54.8%  |  Leaky val accuracy: 11.6% (diverged)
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
Leaky peak: 1,862 MB  |  Fixed peak: 722 MB  |  Ratio: 2.58x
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
Leaky peak: 9,930 MB  |  Fixed peak: 893 MB  |  Ratio: 11.11x
```

**What to take away:** When using mixed precision, make sure the autocast scope covers everything from forward through loss computation. Capturing intermediates outside the scope defeats the purpose.

---

## Summary

All four leaks were clearly visible on MPS with Stormlog profiling. The smallest ratio was 2.58x (device tensor retention) and the largest was 13.47x (forward hooks). Every fixed run landed within 5 percentage points of the baseline accuracy, confirming the fixes do not degrade model quality.

The full comparison table is in [reports/comparison.md](reports/comparison.md).
