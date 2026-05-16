# Expected: Missing zero_grad

Numbers from the most recent run on Mac mini M4 (16 GB).

| Variant | Peak (MB) | Slope (MB/s) | Val Acc | Wall (s) |
|---------|-----------|-------------|---------|----------|
| Leaky | 8,337 | 74.69 | 0.1157 | 104.6 |
| Fixed | 706 | -0.06 | 0.5483 | 84.0 |

**Ratio: 11.81x**

The leaky run also diverged to near-chance accuracy (11.6%), confirming that the accumulated gradients corrupted the optimizer state. The fixed run trained normally.
