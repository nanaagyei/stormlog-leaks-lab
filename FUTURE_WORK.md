# Future Work

This repo covers four memory leak patterns on Apple Silicon (MPS). Here is what comes next.

## CUDA comparison

Run the same four leaks on an NVIDIA GPU and compare peak memory, slopes, and whether the leaks are even visible through CUDA's caching allocator. This is the key claim behind the LinkedIn post: a leak that is loud on MPS may be silent on CUDA. The comparison would make that claim concrete.

Candidate hardware: any Ampere or Hopper GPU (A100, H100, or a rented T4/A10G on Colab or jarvislabs).

## Cloud GPU execution

Add a Colab notebook or a jarvislabs launch script so readers can reproduce the CUDA side without owning a GPU. The MPS side requires a Mac, but the CUDA comparison should be accessible to anyone.

## More leak patterns

Candidates for a second batch of leaks:

- **DataLoader workers holding device refs.** `num_workers > 0` with tensors moved to device inside the dataset `__getitem__`. Each worker forks a copy of the device tensor.
- **Retained validation outputs.** Storing the entire validation set's predictions on device for computing metrics at the end of the epoch.
- **Model checkpoint without `state_dict`.** Calling `torch.save(model, path)` instead of `torch.save(model.state_dict(), path)`, which serializes the entire model graph including cached activations.
- **Gradient accumulation with wrong scaler step.** In mixed precision with gradient accumulation, calling `scaler.step()` on every micro-batch instead of every accumulation boundary.

## Distributed training

Extend the lab to DDP (DistributedDataParallel) on a multi-GPU node. Memory leaks in the gradient synchronization buffers are a separate class of bug that does not appear in single-GPU training. Stormlog's distributed identity fields (`job_id`, `rank`, `local_rank`, `world_size`) and cross-rank timeline visualization (`MemoryVisualizer.plot_cross_rank_timeline()`) are designed for exactly this.

## Stormlog integration improvements

Use the findings from this repo to improve Stormlog's leak detection heuristics. Specifically:

- Auto-detect unbounded list growth in forward hooks (pattern 1).
- Warn when `zero_grad` is not called between `backward` and `step` (pattern 2).
- Flag device tensors that survive across training steps without being consumed (pattern 3).
- Validate autocast scope boundaries against intermediate capture (pattern 4).

## CI regression gating with the benchmark harness

Stormlog ships a benchmark harness (`examples.cli.benchmark_harness`) designed for CI/CD pipelines. Future work:

- **Baseline capture**: Run the full leaks lab once, save the metrics JSON as a baseline artifact.
- **Regression gating**: On every PR, re-run the lab and compare against the baseline using `--gate-mode regression` with configurable tolerances. This catches new leaks introduced by code changes.
- **Budget gating**: Define absolute memory budgets per run (e.g. "baseline must stay under 800 MB peak") and enforce them with `--gate-mode budget`.

Example CI integration:

```bash
# Capture baseline (run once, commit the output)
python -m examples.cli.benchmark_harness --profile pr --mode all --iterations 5000 \
  --output docs/benchmarks/baseline.json

# Gate on PR
python -m examples.cli.benchmark_harness --check --profile pr --mode all \
  --gate-mode regression --baseline docs/benchmarks/baseline.json \
  --tolerances docs/benchmarks/tolerances.json
```

## gpumemprof analyze integration

The current comparison script (`scripts/07_compare_runs.py`) computes metrics from raw JSON. A future version could invoke `gpumemprof analyze` programmatically to leverage Stormlog's built-in `gap_analysis`, `critical_issues`, and `collective_attribution` heuristics. This would provide more authoritative leak detection than manual slope calculation.

## MemoryAnalyzer integration

Stormlog's `MemoryAnalyzer` class provides programmatic access to leak detection heuristics:

```python
from stormlog import MemoryAnalyzer
analyzer = MemoryAnalyzer(profiler)
patterns = analyzer.analyze_memory_patterns()
gaps = analyzer.analyze_memory_gaps()
report = analyzer.generate_optimization_report()
```

Integrating this into the comparison script would add pattern classification, gap analysis (allocated vs. reserved discrepancy), and optimization recommendations for each run.
