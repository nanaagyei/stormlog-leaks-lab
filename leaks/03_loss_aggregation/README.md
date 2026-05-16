# Leak 3: Device Tensor Retention

## The pattern

Per-batch outputs and input tensors are stored on the device for "end-of-epoch analysis" instead of being converted to CPU or scalar values.

```python
_epoch_outputs.append(outputs.detach().clone())
_epoch_outputs.append(images.detach().clone())
```

## Why it leaks

Each retained tensor stays in MPS memory. A `[128, 3, 32, 32]` image batch clone is about 1.5 MB. After 390 batches, the accumulated clones consume over 1 GB that could have been freed.

This is the same underlying problem as the classic `running_loss += loss` pattern (where `loss` is a device tensor instead of a Python float), but with larger tensors to make it clearly visible in the profile.

## The fix

```python
running_loss += loss.item()  # Python float, severs the device reference
```

For scalar metrics, call `.item()`. For tensors you need to keep, call `.cpu()`. Compute metrics inline and store only the result.

If you remember nothing else from this repo, remember this one.

## Files

- `leaky.py` -- Stores per-batch outputs and inputs on MPS.
- `fixed.py` -- Computes metrics inline with `.item()`.
- `EXPECTED.md` -- Memory numbers from the most recent run.
