# Expected: Device Tensor Retention

Numbers from the most recent run on Mac mini M4 (16 GB).

| Variant | Peak (MB) | Slope (MB/s) | Val Acc | Wall (s) |
|---------|-----------|-------------|---------|----------|
| Leaky | 1,862 | 20.46 | 0.5115 | 81.1 |
| Fixed | 722 | 0.07 | 0.5257 | 83.2 |

**Ratio: 2.58x**

The smallest ratio among the four leaks, but still clearly visible in the profile. The positive slope (20.46 MB/s) in the leaky run confirms linear memory growth across batches.
