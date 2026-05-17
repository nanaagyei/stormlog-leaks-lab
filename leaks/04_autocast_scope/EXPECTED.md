# Expected: Autocast Scope

Numbers from the most recent run on Mac mini M4 (16 GB).

| Variant | Peak (MB) | Slope (MB/s) | Val Acc | Wall (s) |
|---------|-----------|-------------|---------|----------|
| Leaky | 10,209 | 111.73 | 0.5306 | 90.0 |
| Fixed | 887 | -0.55 | 0.5294 | 87.8 |

**Ratio: 11.51x**

The leaky run hit 10.2 GB of MPS allocations. The fixed run's slightly higher baseline (887 MB vs 704 MB baseline) is expected because autocast itself adds some memory overhead from maintaining FP16 copies of model weights.
