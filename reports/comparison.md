# Stormlog Leaks Lab -- Comparison Report

Generated from artifacts in `artifacts/`.

## All Runs

| Run | Peak (MB) | Slope (MB/s) | Val Acc | Wall (s) | Alerts |
|-----|-----------|-------------|---------|----------|--------|
| baseline | 703.9 | 0.0621 | 0.4684 | 164.4 | 333 |
| leak_01_leaky | 11612.0 | 68.1867 | 0.5502 | 150.8 | 116 |
| leak_01_fixed | 712.6 | -0.3888 | 0.4480 | 151.6 | 397 |
| leak_02_leaky | 7265.9 | 67.8930 | 0.1068 | 104.4 | 109 |
| leak_02_fixed | 705.6 | -0.0737 | 0.5103 | 87.0 | 178 |
| leak_03_leaky | 1903.9 | 19.9527 | 0.5209 | 85.2 | 163 |
| leak_03_fixed | 730.1 | -0.3109 | 0.5270 | 85.2 | 177 |
| leak_04_leaky | 10208.8 | 111.7265 | 0.5306 | 90.0 | 81 |
| leak_04_fixed | 887.1 | -0.5513 | 0.5294 | 87.8 | 198 |
| leak_05_leaky | 3095.1 | 30.5146 | 0.3955 | 94.7 | 199 |
| leak_05_fixed | 703.7 | 0.5115 | 0.5181 | 88.7 | 182 |
| leak_06_leaky | 1103.1 | 1.4698 | 0.4556 | 93.4 | 210 |
| leak_06_fixed | 930.0 | -0.5662 | 0.4366 | 93.5 | 212 |
| leak_07_leaky | OOM | OOM | OOM | OOM | OOM |
| leak_07_fixed | 703.7 | 0.1631 | 0.4802 | 110.0 | 225 |
| leak_08_leaky | 1975.4 | 21.0478 | 0.5231 | 86.1 | 162 |
| leak_08_fixed | 719.7 | -0.0351 | 0.4156 | 88.7 | 182 |

## Leak-by-Leak Comparison

| Leak | Leaky Peak (MB) | Fixed Peak (MB) | Ratio | Fixed Acc | Baseline Acc |
|------|----------------|----------------|-------|-----------|-------------|
| Forward Hook Activations | 11612.0 | 712.6 | 16.29x | 0.4480 | 0.4684 |
| Missing zero_grad | 7265.9 | 705.6 | 10.30x | 0.5103 | 0.4684 |
| Device Tensor Retention | 1903.9 | 730.1 | 2.61x | 0.5270 | 0.4684 |
| Autocast Scope | 10208.8 | 887.1 | 11.51x | 0.5294 | 0.4684 |
| Optimizer State Duplication | 3095.1 | 703.7 | 4.40x | 0.5181 | 0.4684 |
| Gradient Accumulation Scaler | 1103.1 | 930.0 | 1.19x | 0.4366 | 0.4684 |
| Retained Validation Outputs | OOM | 703.7 | OOM | 0.4802 | 0.4684 |
| Detached Graph Fragments | 1975.4 | 719.7 | 2.74x | 0.4156 | 0.4684 |

## Telemetry Summary

| Run | Events | Samples | Phase Transitions |
|-----|--------|---------|-------------------|
| baseline | 917 | 326 | 12 |
| leak_01_leaky | 951 | 299 | 12 |
| leak_01_fixed | 1007 | 300 | 12 |
| leak_02_leaky | 651 | 207 | 12 |
| leak_02_fixed | 446 | 172 | 12 |
| leak_03_leaky | 553 | 169 | 12 |
| leak_03_fixed | 447 | 169 | 12 |
| leak_04_leaky | 491 | 178 | 12 |
| leak_04_fixed | 484 | 174 | 12 |
| leak_05_leaky | 494 | 187 | 12 |
| leak_05_fixed | 458 | 176 | 12 |
| leak_06_leaky | 602 | 185 | 12 |
| leak_06_fixed | 590 | 185 | 12 |
| leak_07_fixed | 517 | 218 | 12 |
| leak_08_leaky | 593 | 170 | 12 |
| leak_08_fixed | 410 | 175 | 12 |

## Alert Summary

- **baseline**: 333 alert(s)
  - Large allocation detected: 170.54 MB (170.5 MB)
  - High fragmentation: 86.7% (170.5 MB)
  - High fragmentation: 86.7% (170.8 MB)
  - ... and 330 more
- **leak_01_leaky**: 116 alert(s)
  - Large allocation detected: 206.80 MB (206.8 MB)
  - High fragmentation: 83.9% (206.8 MB)
  - High fragmentation: 84.5% (198.8 MB)
  - ... and 113 more
- **leak_01_fixed**: 397 alert(s)
  - Large allocation detected: 170.80 MB (170.8 MB)
  - High fragmentation: 86.8% (170.8 MB)
  - Large allocation detected: 525.17 MB (696.0 MB)
  - ... and 394 more
- **leak_02_leaky**: 109 alert(s)
  - Large allocation detected: 170.90 MB (170.9 MB)
  - High fragmentation: 86.7% (170.9 MB)
  - High fragmentation: 86.6% (172.0 MB)
  - ... and 106 more
- **leak_02_fixed**: 178 alert(s)
  - Large allocation detected: 170.82 MB (170.8 MB)
  - High fragmentation: 86.8% (170.8 MB)
  - High fragmentation: 86.8% (170.8 MB)
  - ... and 175 more
- **leak_03_leaky**: 163 alert(s)
  - Large allocation detected: 178.83 MB (178.8 MB)
  - High fragmentation: 86.1% (178.8 MB)
  - High fragmentation: 82.7% (221.8 MB)
  - ... and 160 more
- **leak_03_fixed**: 177 alert(s)
  - Large allocation detected: 170.82 MB (170.8 MB)
  - High fragmentation: 86.8% (170.8 MB)
  - High fragmentation: 86.8% (170.8 MB)
  - ... and 174 more
- **leak_04_leaky**: 81 alert(s)
  - Large allocation detected: 171.29 MB (171.3 MB)
  - High fragmentation: 86.7% (171.3 MB)
  - High fragmentation: 82.9% (220.1 MB)
  - ... and 78 more
- **leak_04_fixed**: 198 alert(s)
  - Large allocation detected: 161.45 MB (161.5 MB)
  - High fragmentation: 87.4% (161.5 MB)
  - High fragmentation: 87.4% (161.5 MB)
  - ... and 195 more
- **leak_05_leaky**: 199 alert(s)
  - Large allocation detected: 170.54 MB (170.5 MB)
  - High fragmentation: 86.7% (170.5 MB)
  - High fragmentation: 86.7% (170.8 MB)
  - ... and 196 more
- **leak_05_fixed**: 182 alert(s)
  - Large allocation detected: 170.82 MB (170.8 MB)
  - High fragmentation: 86.7% (170.8 MB)
  - High fragmentation: 86.7% (170.8 MB)
  - ... and 179 more
- **leak_06_leaky**: 210 alert(s)
  - Large allocation detected: 369.68 MB (369.7 MB)
  - High fragmentation: 71.2% (369.7 MB)
  - High fragmentation: 91.0% (115.1 MB)
  - ... and 207 more
- **leak_06_fixed**: 212 alert(s)
  - High fragmentation: 92.9% (91.1 MB)
  - Large allocation detected: 653.18 MB (744.3 MB)
  - High fragmentation: 42.3% (744.3 MB)
  - ... and 209 more
- **leak_07_fixed**: 225 alert(s)
  - Large allocation detected: 170.54 MB (170.5 MB)
  - High fragmentation: 86.7% (170.5 MB)
  - High fragmentation: 86.7% (170.5 MB)
  - ... and 222 more
- **leak_08_leaky**: 162 alert(s)
  - Large allocation detected: 170.54 MB (170.5 MB)
  - High fragmentation: 86.7% (170.5 MB)
  - High fragmentation: 83.3% (213.8 MB)
  - ... and 159 more
- **leak_08_fixed**: 182 alert(s)
  - Large allocation detected: 170.82 MB (170.8 MB)
  - High fragmentation: 86.8% (170.8 MB)
  - High fragmentation: 86.8% (170.8 MB)
  - ... and 179 more

## Acceptance Criteria

- **Forward Hook Activations**: ratio=16.29x [PASS], fixed acc diff=0.0204 [PASS]
- **Missing zero_grad**: ratio=10.30x [PASS], fixed acc diff=0.0419 [PASS]
- **Device Tensor Retention**: ratio=2.61x [PASS], fixed acc diff=0.0586 [PASS]
- **Autocast Scope**: ratio=11.51x [PASS], fixed acc diff=0.0610 [PASS]
- **Optimizer State Duplication**: ratio=4.40x [PASS], fixed acc diff=0.0497 [PASS]
- **Gradient Accumulation Scaler**: ratio=1.19x [FAIL], fixed acc diff=0.0318 [PASS]
- **Retained Validation Outputs**: leaky=OOM [PASS], fixed acc diff=0.0118 [PASS]
- **Detached Graph Fragments**: ratio=2.74x [PASS], fixed acc diff=0.0528 [PASS]

**Some acceptance criteria NOT met.** Review the failed items above.

## Exploring Results with Stormlog

Load any run's telemetry in the Stormlog TUI for interactive exploration:

```bash
stormlog
# Navigate to Diagnostics tab > enter: artifacts/leak_01_leaky/events.json
```

Or use the CLI for a text report:

```bash
gpumemprof analyze artifacts/leak_01_leaky/events.json --format txt --visualization --plot-dir ./plots
```
