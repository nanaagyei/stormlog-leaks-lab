# Leak 5: Optimizer State Duplication

## The bug

Every 20 batches, a new Adam optimizer is created and run for one step.
Adam allocates two moment buffers (exp_avg and exp_avg_sq) per parameter
on the first `step()` call. For ResNet-18 (~11M parameters), each
optimizer instance holds ~88 MB of device memory in these buffers.

The old optimizer is appended to a Python list and never freed. After
200 batches (10 duplicates), ~880 MB of stale moment buffers occupy
the GPU.

## Why it happens in practice

- Experimenting with optimizer hyperparameters mid-training by creating
  a new optimizer instead of modifying `optimizer.param_groups`
- Implementing per-epoch learning rate schedules by constructing a new
  optimizer instead of using `torch.optim.lr_scheduler`
- Accidental re-creation inside a training loop

## The fix

Use a single optimizer for the entire run. Change hyperparameters via
`optimizer.param_groups[0]['lr'] = new_lr` or use a scheduler.

## Cross-platform behavior

On both MPS and CUDA, Adam moment buffers are allocated on device.
The leak should be visible on both backends, though CUDA's caching
allocator may delay when the growth appears in `memory_allocated`.
