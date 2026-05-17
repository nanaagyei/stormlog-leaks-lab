# Expected: Device Tensor Retention

Numbers from the most recent run on Mac mini M4 (16 GB).

| Variant | Peak (MB) | Slope (MB/s) | Val Acc | Wall (s) |
|---------|-----------|-------------|---------|----------|
| Leaky | 1,904 | 19.95 | 0.5209 | 85.2 |
| Fixed | 730 | -0.31 | 0.5270 | 85.2 |

**Ratio: 2.61x**

The smallest ratio among the four leaks, but still clearly visible in the profile. The positive slope (19.95 MB/s) in the leaky run confirms linear memory growth across batches.
