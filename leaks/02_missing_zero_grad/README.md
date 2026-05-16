# Leak 2: Missing zero_grad

## The pattern

The training step omits `optimizer.zero_grad()`. Gradients accumulate across batches. Code that inspects or logs gradients (computing norms, storing snapshots) creates new device tensors proportional to the accumulated gradient values.

## Why it leaks

On MPS, gradient buffers are allocated once and reused. The raw buffer size does not grow just from missing `zero_grad`. But any real-world code that touches gradients for monitoring, logging, or debugging creates new tensors on the device. When gradients are accumulated (not zeroed), the norms grow exponentially, and any tensor allocated proportional to those norms grows with them.

Additionally, the stale accumulated gradients corrupt the optimizer's update direction, causing training to diverge.

## The fix

Add `optimizer.zero_grad(set_to_none=True)` at the start of each training step.

`set_to_none=True` is the modern preferred form because it actually frees the gradient buffers rather than zeroing them in-place. The default (`set_to_none=False`) zeros the memory but keeps the allocation, which still wastes device memory if the gradient tensors have varying sparsity.

## Files

- `leaky.py` -- Omits zero_grad, stores gradient-norm-proportional tensors.
- `fixed.py` -- Calls `zero_grad(set_to_none=True)` at the start of each step.
- `EXPECTED.md` -- Memory numbers from the most recent run.
