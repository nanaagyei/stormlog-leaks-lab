# Leak 6: Gradient Accumulation with Wrong Scaler Step

## The bug

Mixed precision training with gradient accumulation requires careful
coordination of `GradScaler.step()` and `GradScaler.update()`. The
leaky version calls both on **every micro-batch** instead of only at
accumulation boundaries (every K micro-batches).

This has two effects:
1. **Functional:** Defeats gradient accumulation -- effective batch
   size equals micro-batch size, not K * micro-batch size.
2. **Memory:** Each step creates optimizer state updates and the leaked
   version retains references to scaled loss tensors and output clones
   in an unbounded list.

## Why it happens in practice

- Copy-pasting a non-accumulation training loop and adding accumulation
  without restructuring the step/update calls
- Misunderstanding when `scaler.step()` should be called in the
  accumulation cycle

## The fix

Only call `scaler.step(optimizer)` and `scaler.update()` when
`micro_step % accum_steps == 0`. Call `optimizer.zero_grad()` after
`scaler.update()`, not before each micro-batch.

## Cross-platform behavior

GradScaler is essential on CUDA for stable FP16 training (prevents
gradient underflow). On MPS, GradScaler support varies -- this leak
gracefully falls back to standard autocast without GradScaler. The
cross-platform comparison shows whether the scaler-specific memory
overhead is visible on both backends.
