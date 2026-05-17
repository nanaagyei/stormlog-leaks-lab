# Leak 4: Autocast Scope

## The pattern

`torch.autocast(device_type="mps", dtype=torch.float16)` wraps only the forward pass. Intermediates are captured outside the scope in an unbounded list.

```python
with torch.autocast(device_type="mps", dtype=torch.float16):
    outputs = model(images)

# Outside autocast: loss computed in FP32, intermediates retained
loss = criterion(outputs.float(), labels)
_intermediates.append(outputs.detach())
_intermediates.append(images.detach().clone())
```

## Why it leaks

The leak mechanism is the unbounded `_intermediates` list that grows linearly across batches, retaining model outputs and input clones in FP32. The narrow autocast scope is the realistic context — people scope it too tightly when debugging loss scaling issues, and once they're already juggling dtypes, capturing intermediates "for debugging" feels harmless. But it is the unbounded retention that exhausts memory, not the FP16/FP32 duplication itself.

The `outputs.float()` cast creates a temporary FP32 copy for the loss computation. This is wasteful but not the source of the leak — the cast is per-step and gets freed after `backward()`.

## The fix

```python
with torch.autocast(device_type="mps", dtype=torch.float16):
    outputs = model(images)
    loss = criterion(outputs, labels)
# No intermediate capture
loss.backward()
```

Two changes: widen the autocast scope to cover forward + loss (eliminating the manual `.float()` cast), and stop capturing intermediates. The first is good practice for mixed precision. The second is what actually stops the memory growth.

## Autocast on MPS

`torch.autocast(device_type="mps")` is supported in PyTorch 2.12.0. This was verified before implementing this leak. If you are on an older PyTorch version and autocast does not work on MPS, this leak pattern would need to be substituted.

## Files

- `leaky.py` -- Narrow autocast scope, captures intermediates outside.
- `fixed.py` -- Full autocast scope, no intermediate retention.
- `EXPECTED.md` -- Memory numbers from the most recent run.
