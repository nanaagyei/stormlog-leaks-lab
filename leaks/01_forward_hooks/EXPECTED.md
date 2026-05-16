# Expected: Forward Hook Activations

Numbers from the most recent run on Mac mini M4 (16 GB).

| Variant | Peak (MB) | Slope (MB/s) | Val Acc | Wall (s) |
|---------|-----------|-------------|---------|----------|
| Leaky | 9,482 | 111.85 | 0.5105 | 84.1 |
| Fixed | 704 | 0.60 | 0.4871 | 84.3 |

**Ratio: 13.47x**

The leaky run allocated 9.5 GB of MPS memory, nearly exhausting the 16 GB unified memory on the M4. The fixed run stayed under 1 GB, close to the baseline (687 MB).
