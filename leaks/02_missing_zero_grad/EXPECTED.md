# Expected: Missing zero_grad

Numbers from the most recent run on Mac mini M4 (16 GB).

| Variant | Peak (MB) | Slope (MB/s) | Val Acc | Wall (s) |
|---------|-----------|-------------|---------|----------|
| Leaky | 7,266 | 67.89 | 0.1068 | 104.4 |
| Fixed | 706 | -0.07 | 0.5103 | 87.0 |

**Ratio: 10.30x**

Two separate findings from the same root cause:

1. **Memory leak** (measured by Stormlog): 10.30x peak ratio. Accumulated gradients cause growing auxiliary tensor allocations.
2. **Accuracy collapse** (measured by validation): leaky accuracy drops to 10.7% (chance). Gradient accumulation corrupts the optimizer's update direction.

The fixed run trained normally.
