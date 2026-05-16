# Future Work

This repo covers four memory leak patterns on Apple Silicon (MPS). Here is what comes next.

## CUDA comparison

Run the same four leaks on an NVIDIA GPU and compare peak memory, slopes, and whether the leaks are even visible through CUDA's caching allocator. This is the key claim behind the LinkedIn post: a leak that is loud on MPS may be silent on CUDA. The comparison would make that claim concrete.

Candidate hardware: any Ampere or Hopper GPU (A100, H100, or a rented T4/A10G on Colab or jarvislabs).

## Cloud GPU execution

Add a Colab notebook or a jarvislabs launch script so readers can reproduce the CUDA side without owning a GPU. The MPS side requires a Mac, but the CUDA comparison should be accessible to anyone.

## More leak patterns

Candidates for a second batch of leaks:

- **DataLoader workers holding device refs.** `num_workers > 0` with tensors moved to device inside the dataset `__getitem__`. Each worker forks a copy of the device tensor.
- **Retained validation outputs.** Storing the entire validation set's predictions on device for computing metrics at the end of the epoch.
- **Model checkpoint without `state_dict`.** Calling `torch.save(model, path)` instead of `torch.save(model.state_dict(), path)`, which serializes the entire model graph including cached activations.
- **Gradient accumulation with wrong scaler step.** In mixed precision with gradient accumulation, calling `scaler.step()` on every micro-batch instead of every accumulation boundary.

## Distributed training

Extend the lab to DDP (DistributedDataParallel) on a multi-GPU node. Memory leaks in the gradient synchronization buffers are a separate class of bug that does not appear in single-GPU training.

## Stormlog integration improvements

Use the findings from this repo to improve Stormlog's leak detection heuristics. Specifically:

- Auto-detect unbounded list growth in forward hooks (pattern 1).
- Warn when `zero_grad` is not called between `backward` and `step` (pattern 2).
- Flag device tensors that survive across training steps without being consumed (pattern 3).
