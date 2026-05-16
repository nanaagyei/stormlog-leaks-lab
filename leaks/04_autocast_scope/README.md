# Leak 4: Autocast Scope

## The pattern

`torch.autocast(device_type="mps", dtype=torch.float16)` wraps only the forward pass. Intermediate tensors captured outside the scope are in FP32, and copies of the FP16 intermediates from inside the scope are also retained.

```python
with torch.autocast(device_type="mps", dtype=torch.float16):
    outputs = model(images)

# Outside autocast: FP32 intermediates captured
loss = criterion(outputs.float(), labels)
_intermediates.append(outputs.detach())
_intermediates.append(images.detach().clone())
```

## Why it leaks

When autocast is active, intermediate tensors may be stored in FP16. When you capture those tensors outside the autocast scope and also clone the original FP32 inputs, you end up with both precision copies alive in memory. The list of intermediates grows linearly across batches.

## The fix

```python
with torch.autocast(device_type="mps", dtype=torch.float16):
    outputs = model(images)
    loss = criterion(outputs, labels)
# No intermediate capture outside the scope
loss.backward()
```

Wrap the entire forward + loss computation in a single autocast scope. Do not store intermediate tensors outside the scope.

## Autocast on MPS

`torch.autocast(device_type="mps")` is supported in PyTorch 2.12.0. This was verified before implementing this leak. If you are on an older PyTorch version and autocast does not work on MPS, this leak pattern would need to be substituted.

## Files

- `leaky.py` -- Narrow autocast scope, captures intermediates outside.
- `fixed.py` -- Full autocast scope, no intermediate retention.
- `EXPECTED.md` -- Memory numbers from the most recent run.
