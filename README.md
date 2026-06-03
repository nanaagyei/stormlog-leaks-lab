# stormlog-leaks-lab

A hands-on catalog of eight PyTorch memory leak patterns on Apple Silicon (MPS) and NVIDIA CUDA, demonstrated and fixed.

## What this is and is not

This repo demonstrates eight common PyTorch memory leaks, profiled with [Stormlog](https://github.com/Silas-Asamoah/stormlog). Each leak is shown on a real workload (CIFAR-10, ResNet-18) and fixed with a minimal code change. All eight patterns have been run on both MPS (Mac mini M4) and CUDA (NVIDIA A30, 24 GB) to answer the question: *does CUDA's caching allocator mask leaks that MPS exposes?*

The cross-platform comparison is in [reports/cross_platform_comparison.md](reports/cross_platform_comparison.md). The broader [Stormlog tutorial](https://github.com/Silas-Asamoah/stormlog_tutorial) covers one leak (DeviceTensorRetention) on synthetic data with an MLP. This repo covers eight different leaks on real data with a real model.

## Why I built this

I am one of three Stormlog maintainers. I built this leaks lab to stress-test our Stormlog profiler on a more diverse set of leak patterns than our existing tutorial covers. The same code can leak on MPS and be quiet on CUDA, so building a catalog on MPS is genuinely informative. If you only profile on the backend your training cluster uses, you may be shipping leaks that surface later.

## The eight leaks

- **Leak 1: Forward Hook Activations** ([leaks/01_forward_hooks/](leaks/01_forward_hooks/)) -- A forward hook appends activation tensors to a growing list. `detach()` does not move the tensor off the device.
- **Leak 2: Missing zero_grad** ([leaks/02_missing_zero_grad/](leaks/02_missing_zero_grad/)) -- Omitting `optimizer.zero_grad()` lets gradient-dependent state accumulate on the device.
- **Leak 3: Device Tensor Retention** ([leaks/03_loss_aggregation/](leaks/03_loss_aggregation/)) -- Storing per-batch outputs and inputs on the device for "later analysis" instead of calling `.item()` or `.cpu()`.
- **Leak 4: Autocast Scope** ([leaks/04_autocast_scope/](leaks/04_autocast_scope/)) -- Wrapping only the forward pass in `torch.autocast` while capturing intermediates outside the scope in FP32.
- **Leak 5: Optimizer State Duplication** ([leaks/05_optimizer_state_duplication/](leaks/05_optimizer_state_duplication/)) -- Creating throwaway Adam optimizers without cleanup. Each holds ~88 MB of moment buffers on the device.
- **Leak 6: Gradient Accumulation Scaler** ([leaks/06_grad_accum_scaler/](leaks/06_grad_accum_scaler/)) -- Calling `scaler.step()` every micro-batch instead of every accumulation boundary, plus retaining scaled loss references.
- **Leak 7: Retained Validation Outputs** ([leaks/07_retained_val_outputs/](leaks/07_retained_val_outputs/)) -- Extra forward pass without `torch.no_grad()`, storing outputs with autograd graph alive. OOM'd a 24 GB A30 at 22.9 GB.
- **Leak 8: Detached Graph Fragments** ([leaks/08_detached_graph_fragments/](leaks/08_detached_graph_fragments/)) -- Orphan `.detach().requires_grad_(True)` leaf nodes with auxiliary loss computation, stored in an unbounded list.

## Hardware and software

### MPS (local)

- Mac mini M4, 16 GB unified memory
- Python 3.11.15
- PyTorch 2.12.0 (MPS backend)
- Stormlog 0.3.4 (with viz extras for timeline generation)
- torchvision 0.27.0
- matplotlib 3.10.9

### CUDA (cloud)

- NVIDIA A30, 24 GB VRAM (Ampere architecture)
- JarvisLabs spot instance ($0.29/hr, total cost: $0.20)
- PyTorch 2.12.0+cu130
- CUDA 13.0, cuDNN 90400

Exact versions are pinned in `requirements.txt` (MPS) and `requirements-cuda.txt` (CUDA).

## Setup

Using uv (recommended):

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python scripts/00_verify_env.py
```

Using conda:

```bash
conda env create -f environment.yml
conda activate stormlog-leaks-lab-mps
python scripts/00_verify_env.py
```

The verify script checks Python, PyTorch, device availability (CUDA/MPS/CPU), Stormlog, and runs `gpumemprof info` to confirm the CLI is working. It also runs a phase tracking smoke test to verify the profiler is correctly configured.

## Run the full walkthrough

### MPS (local)

```bash
bash run_all.sh
```

This runs all 17 training experiments (1 baseline + 8 leaks x 2 variants) and generates the comparison report. Expected wall clock is roughly 20 minutes on a Mac mini M4.

### CUDA (JarvisLabs)

```bash
bash run_cuda.sh
```

Or on a remote JarvisLabs instance:

```bash
jl run . --script run_cuda.sh --on <machine_id> --json --yes
```

### Cross-platform comparison

After running on both backends:

```bash
python scripts/12_compare_cross_platform.py
```

## Results

### MPS Results

See [reports/comparison.md](reports/comparison.md). Regenerate with `python scripts/07_compare_runs.py`.

| Leak | Leaky Peak | Fixed Peak | Ratio |
|------|-----------|-----------|-------|
| Forward Hook Activations | 11,612 MB | 713 MB | 16.29x |
| Missing zero_grad | 7,266 MB | 706 MB | 10.30x |
| Device Tensor Retention | 1,904 MB | 730 MB | 2.61x |
| Autocast Scope | 10,209 MB | 887 MB | 11.51x |
| Optimizer State Duplication | 3,095 MB | 704 MB | 4.40x |
| Gradient Accumulation Scaler | 1,103 MB | 930 MB | 1.19x |
| Retained Validation Outputs | OOM @ 20 GB | 704 MB | OOM |
| Detached Graph Fragments | 1,975 MB | 720 MB | 2.74x |

Baseline peak: 704 MB. Baseline val accuracy: 46.8%.

### CUDA Results

See [reports/cross_platform_comparison.md](reports/cross_platform_comparison.md). Regenerate with `python scripts/12_compare_cross_platform.py`.

| Leak | CUDA Peak | CUDA Ratio | Notes |
|------|----------|-----------|-------|
| Forward Hook Activations | 1,983 MB | 2.93x | Visible on both |
| Missing zero_grad | 4,967 MB | 7.33x | Visible on both |
| Device Tensor Retention | 1,298 MB | 1.90x | Visible on both |
| Autocast Scope | 891 MB | 2.13x | Visible on both |
| Optimizer State Duplication | 2,072 MB | 3.04x | CUDA confirmed |
| Gradient Accumulation Scaler | 422 MB | 0.92x | Masked by CUDA allocator |
| Retained Validation Outputs | OOM | — | OOM'd 24 GB A30 at 22.9 GB |
| Detached Graph Fragments | 1,118 MB | 1.64x | CUDA confirmed |

CUDA baseline peak: 662 MB. CUDA baseline val accuracy: 52.3%. CUDA runs are ~13x faster than MPS.

### Key findings

- **Leak 7 is catastrophic.** OOM'd both a 24 GB NVIDIA A30 (at 22.9 GB) and a 16 GB Mac mini M4 (at 20 GB). The most severe leak in the catalog.
- **6 of 8 leaks are visible on both backends.** They are severe enough to overwhelm CUDA's caching allocator.
- **Leak 6 (GradScaler) is effectively silent on both backends** at this training scale. CUDA ratio of 0.92x, MPS ratio of 1.19x. The leak mechanism is present but doesn't accumulate enough memory to be dramatic in a 5-epoch run.
- **CUDA runs are ~13x faster** (12.3s vs 164.4s for baseline), which means leaks that are slow to manifest on MPS can OOM much faster on larger CUDA GPUs with bigger datasets.

## Stormlog instrumentation

Every run in this lab uses a consistent Stormlog instrumentation stack. The shared configuration lives in [shared/tracking.py](shared/tracking.py) and [shared/training_loop.py](shared/training_loop.py).

### Phase tracking

Each epoch and the validation pass are wrapped in `tracker.phase()` context managers. This attributes memory samples to specific workload stages in the exported telemetry. You will see `phase_enter` and `phase_exit` events in the JSON export (12 phase transitions per run: 5 epochs + 1 validation, enter + exit each).

### Alert callbacks

An `AlertRecorder` is attached to the tracker via `add_alert_callback()`. It captures fragmentation and large-allocation warnings in real time, suppressing console output after the first few to keep logs readable. The full alert log is saved to `artifacts/{run}/alerts.json`. Warning and critical thresholds are set at 85% and 95% respectively -- generous for MPS, which reports high fragmentation by design (reserved >> allocated).

### Memory timelines

After each run, a PNG timeline plot is generated from `tracker.get_memory_timeline()` and saved to `artifacts/{run}/timeline.png`. These show the allocation curve over time -- flat for clean runs, rising for leaks. Compare any leaky/fixed pair side-by-side:

```
artifacts/leak_01_leaky/timeline.png  # Rising curve
artifacts/leak_01_fixed/timeline.png  # Flat curve
```

### OOM flight recorder

Enabled on all runs. If an OOM occurs, the recorder dumps the last N events to `artifacts/{run}/oom/` for post-mortem analysis.

### MPS overcommit handling

MPS unified memory allows device_used_bytes to exceed device_total_bytes (overcommit). Stormlog's validation rejects this, so the training loop includes a fallback export path that manually serializes tracker events when the standard `export_events()` fails.

## Exploring results

### Stormlog TUI

For interactive exploration, launch the TUI and load a run's telemetry:

```bash
stormlog
```

Navigate to the **Diagnostics** tab, enter the path to a run's events file (e.g., `artifacts/leak_01_leaky/events.json`), and load the session. The TUI shows phase paths with `(likely)` markers for suspected leak periods, and lets you compare sessions visually.

### gpumemprof CLI

For a text report with optional visualizations:

```bash
gpumemprof analyze artifacts/leak_01_leaky/events.json --format txt
gpumemprof analyze artifacts/leak_01_leaky/events.json --format txt --visualization --plot-dir ./plots
```

The `analyze` command produces sections for `critical_issues`, `high_impact_insights`, and `gap_analysis` -- Stormlog's built-in leak detection heuristics.

For system info:

```bash
gpumemprof info
```

## Artifacts

Each run produces the following in `artifacts/{run_name}/`:

| File | Description |
|------|-------------|
| `events.json` | Full Stormlog telemetry (v3 schema, 19 fields per event) |
| `events.csv` | Same data in CSV format |
| `metrics.json` | Summary: peak MB, slope MB/s, val accuracy, wall clock, alert count |
| `stats.json` | Stormlog `get_statistics()` output |
| `alerts.json` | Alert callback history with timestamps and context |
| `timeline.png` | Memory allocation curve over time |
| `oom/` | OOM flight recorder dump directory (empty unless OOM occurs) |

## What this does not cover

No ROCm. No distributed training. No TensorFlow. See [FUTURE_WORK.md](FUTURE_WORK.md) for planned next steps including distributed DDP training, CI regression gating with Stormlog's benchmark harness, and deeper Stormlog integration improvements.

## Credits

Stormlog maintainers: Prince Agyei Tuffour, Silas Asamoah, Derrick Dwamena.

- [stormlog on PyPI](https://pypi.org/project/stormlog/)
- [stormlog on GitHub](https://github.com/Silas-Asamoah/stormlog)
- [Stormlog tutorial](https://github.com/Silas-Asamoah/stormlog_tutorial) (the methodology inspiration for this repo)

## License

MIT. See [LICENSE](LICENSE).
