# Expected: Autocast Scope

Numbers from the most recent run on Mac mini M4 (16 GB).

| Variant | Peak (MB) | Slope (MB/s) | Val Acc | Wall (s) |
|---------|-----------|-------------|---------|----------|
| Leaky | 9,930 | 101.58 | 0.5415 | 95.2 |
| Fixed | 893 | -0.03 | 0.4921 | 85.4 |

**Ratio: 11.11x**

The leaky run nearly hit 10 GB of MPS allocations. The fixed run's slightly higher baseline (893 MB vs 687 MB baseline) is expected because autocast itself adds some memory overhead from maintaining FP16 copies of model weights.
