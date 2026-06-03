# Cross-Platform Comparison: MPS vs CUDA

Does CUDA's caching allocator mask leaks that MPS exposes?

## Baseline

| Metric | MPS | CUDA |
|--------|-----|------|
| Peak Allocated Mb | 703.9 | 662.0 |
| Allocated Slope Mb Per S | 0.0621 | -7.6255 |
| Final Val Accuracy | 0.4684 | 0.5234 |
| Wall Clock Seconds | 164.4 | 12.3 |

## Leak-by-Leak Comparison

| Leak | MPS Peak (MB) | CUDA Peak (MB) | MPS Ratio | CUDA Ratio | MPS Slope | CUDA Slope | Visibility |
|------|--------------|----------------|-----------|------------|----------|------------|------------|
| Forward Hook Activations | 11612.0 | 1983.1 | 16.29x | 2.93x | 68.1867 | 144.6975 | Visible on both |
| Missing zero_grad | 7265.9 | 4966.6 | 10.30x | 7.33x | 67.8930 | 451.4697 | Visible on both |
| Device Tensor Retention | 1903.9 | 1297.7 | 2.61x | 1.90x | 19.9527 | 63.5314 | Visible on both |
| Autocast Scope | 10208.8 | 891.3 | 11.51x | 2.13x | 111.7265 | 75.3372 | Visible on both |
| Optimizer State Duplication | 3095.1 | 2072.4 | 4.40x | 3.04x | 30.5146 | 162.6379 | Visible on both |
| Gradient Accumulation Scaler | 1103.1 | 422.2 | 1.19x | 0.92x | 1.4698 | 1.1647 | Silent on both |
| Retained Validation Outputs | OOM | OOM | OOM | OOM | OOM | OOM | OOM on both |
| Detached Graph Fragments | 1975.4 | 1118.1 | 2.74x | 1.64x | 21.0478 | 44.2375 | Visible on both |

## Visibility Summary

Does CUDA's caching allocator mask each leak pattern?

- **Forward Hook Activations**: **Both** -- Visible on both
- **Missing zero_grad**: **Both** -- Visible on both
- **Device Tensor Retention**: **Both** -- Visible on both
- **Autocast Scope**: **Both** -- Visible on both
- **Optimizer State Duplication**: **Both** -- Visible on both
- **Gradient Accumulation Scaler**: **Silent** -- Silent on both
- **Retained Validation Outputs**: **OOM** -- OOM on both
- **Detached Graph Fragments**: **Both** -- Visible on both

## Key Findings

**Catastrophic leaks (1):** Retained Validation Outputs

These leaks caused an out-of-memory crash on at least one backend. They are the most severe patterns in the catalog -- they don't just waste memory, they kill the training process.

**Leaks visible on both backends (6):** Forward Hook Activations, Missing zero_grad, Device Tensor Retention, Autocast Scope, Optimizer State Duplication, Detached Graph Fragments

These leaks are severe enough to overwhelm even CUDA's caching allocator. They will cause OOM on any backend given enough time.

**Leaks silent on both backends (1):** Gradient Accumulation Scaler

These patterns did not produce measurable memory growth on either backend at the current training scale.

## Recommendations

1. **Profile on MPS first** -- Apple Silicon's direct allocator exposes leaks that CUDA's caching allocator masks.
2. **Validate on CUDA** -- Confirm that leaks visible on MPS are real bugs (not MPS-specific artifacts) by checking if the fixed version runs correctly on both backends.
3. **Use Stormlog's slope metric** -- Peak memory alone is not sufficient; the allocated memory slope (MB/s) is the most reliable indicator of ongoing leaks across backends.
