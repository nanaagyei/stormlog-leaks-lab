# Future Work

This repo covers eight memory leak patterns on Apple Silicon (MPS) and NVIDIA CUDA. Here is what comes next.

## ~~CUDA comparison~~ DONE

All eight leak patterns have been run on an NVIDIA A30 (24 GB, Ampere) via JarvisLabs spot instances ($0.29/hr). Results are in `artifacts/cuda/` and the cross-platform comparison is in `reports/cross_platform_comparison.md`.

Key finding: all four original leaks are visible on both MPS and CUDA. Leak 7 (retained validation outputs) OOM'd the A30 at 22.9 GB — confirming the leak is real and severe on CUDA too.

## ~~Cloud GPU execution~~ DONE

The repo includes `run_cuda.sh` for one-command execution on JarvisLabs. Total cost was $0.20 for all 17 runs. The `requirements-cuda.txt` and `scripts/run_cuda_all.py` handle everything.

## ~~More leak patterns~~ DONE (4 new patterns)

Four new leak patterns added:

- **Leak 5: Optimizer state duplication.** Creating throwaway Adam optimizers without cleanup. Each holds ~88 MB of moment buffers. CUDA ratio: 3.04x.
- **Leak 6: Gradient accumulation with wrong scaler step.** Calling `scaler.step()` every micro-batch instead of every accumulation boundary. CUDA ratio: 0.92x (masked by CUDA allocator).
- **Leak 7: Retained validation outputs.** Extra forward pass without `no_grad()`, autograd graph retained. OOM'd the 24 GB A30 — the most severe leak in the catalog.
- **Leak 8: Detached graph fragments.** Orphan `.detach().requires_grad_(True)` leaf nodes. CUDA ratio: 1.64x.

Original candidates not implemented (still future work):
- **DataLoader workers holding device refs.** Requires `num_workers > 0` fork semantics.
- **Model checkpoint without `state_dict`.** More about disk waste than GPU memory.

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
