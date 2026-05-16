# Leak 1: Forward Hook Activations

## The pattern

A forward hook on a model layer appends the activation tensor to a Python list for later analysis. The hook calls `.detach()` to disconnect the tensor from the autograd graph, but the tensor stays on the MPS device. The list grows without bound.

## Why it leaks

`tensor.detach()` does not move the tensor off the device. It only disconnects the tensor from the autograd graph so that future backward passes do not flow through it. The underlying storage remains on MPS memory, and the Python list holds a reference that prevents garbage collection.

Each batch adds a `[batch_size, 512, 4, 4]` tensor from `layer4` output. At batch_size=128, that is about 4 MB per batch, accumulating to gigabytes over hundreds of batches.

## The fix

Three changes, any one of which prevents the leak:

1. Use a bounded buffer: `collections.deque(maxlen=1)` instead of an unbounded list.
2. Move the tensor to CPU inside the hook: `output.detach().cpu()`.
3. Remove the hook handle after training with `handle.remove()`.

Best practice is to apply all three.

## Files

- `leaky.py` -- The leaking version with an unbounded list of MPS tensors.
- `fixed.py` -- The fixed version with a bounded deque and CPU transfer.
- `EXPECTED.md` -- Memory numbers from the most recent run.
