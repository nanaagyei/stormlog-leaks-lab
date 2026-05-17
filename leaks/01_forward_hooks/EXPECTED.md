# Expected: Forward Hook Activations

Numbers from the most recent run on Mac mini M4 (16 GB).

| Variant | Peak (MB) | Slope (MB/s) | Val Acc | Wall (s) |
|---------|-----------|-------------|---------|----------|
| Leaky | 11,612 | 68.19 | 0.5502 | 150.8 |
| Fixed | 713 | -0.39 | 0.4480 | 151.6 |

**Ratio: 16.29x**

The leaky run allocated 11.6 GB of MPS memory. The fixed run stayed under 1 GB, close to the baseline (704 MB).
