# stormlog-leaks-lab

A hands-on catalog of four PyTorch memory leak patterns on Apple Silicon, demonstrated and fixed.

## What this is and is not

This repo demonstrates four common PyTorch memory leaks on the MPS backend, profiled with [Stormlog](https://github.com/Silas-Asamoah/stormlog). Each leak is shown on a real workload (CIFAR-10, ResNet-18) and fixed with a minimal code change.

This repo is run on MPS only. Cross-backend claims about CUDA vs MPS behavior reference the broader [Stormlog tutorial](https://github.com/Silas-Asamoah/stormlog_tutorial) rather than direct measurements here. That tutorial covers one leak (DeviceTensorRetention) on synthetic data with an MLP. This repo covers four different leaks on real data with a real model. Different leaks. Different workload. Same profiler.

## Why I built this

I am one of three Stormlog maintainers. I built this leaks lab to stress-test our Stormlog profiler on a more diverse set of leak patterns than our existing tutorial covers. The same code can leak on MPS and be quiet on CUDA, so building a catalog on MPS is genuinely informative. If you only profile on the backend your training cluster uses, you may be shipping leaks that surface later.

## The four leaks

- **Forward Hook Activations** ([leaks/01_forward_hooks/](leaks/01_forward_hooks/)) -- A forward hook appends activation tensors to a growing list. `detach()` does not move the tensor off the device.
- **Missing zero_grad** ([leaks/02_missing_zero_grad/](leaks/02_missing_zero_grad/)) -- Omitting `optimizer.zero_grad()` lets gradient-dependent state accumulate on the device.
- **Device Tensor Retention** ([leaks/03_loss_aggregation/](leaks/03_loss_aggregation/)) -- Storing per-batch outputs and inputs on the device for "later analysis" instead of calling `.item()` or `.cpu()`.
- **Autocast Scope** ([leaks/04_autocast_scope/](leaks/04_autocast_scope/)) -- Wrapping only the forward pass in `torch.autocast` while capturing intermediates outside the scope in FP32.

## Hardware and software

- Mac mini M4, 16 GB unified memory
- Python 3.11.15
- PyTorch 2.12.0 (MPS backend)
- Stormlog 0.3.4 (with viz extras for timeline generation)
- torchvision 0.27.0
- matplotlib 3.10.9

Exact versions are pinned in `requirements.txt`.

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

The verify script checks Python, PyTorch, MPS availability, Stormlog, and runs `gpumemprof info` to confirm the CLI is working. It also runs a phase tracking smoke test to verify the profiler is correctly configured.

## Run the full walkthrough

```bash
bash run_all.sh
```

This runs all 9 training experiments (1 baseline + 4 leaks x 2 variants) and generates the comparison report. Expected wall clock is roughly 12 minutes on a Mac mini M4.

## Results

See [reports/comparison.md](reports/comparison.md). The committed version reflects the most recent local run. Regenerate it yourself with `python scripts/07_compare_runs.py` (or `bash run_all.sh` for the full pipeline).

| Leak | Leaky Peak | Fixed Peak | Ratio |
|------|-----------|-----------|-------|
| Forward Hook Activations | 11,612 MB | 713 MB | 16.29x |
| Missing zero_grad | 7,266 MB | 706 MB | 10.30x |
| Device Tensor Retention | 1,904 MB | 730 MB | 2.61x |
| Autocast Scope | 10,209 MB | 887 MB | 11.51x |

Baseline peak: 704 MB. Baseline val accuracy: 46.8%.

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

No CUDA. No ROCm. No distributed training. No TensorFlow. See [FUTURE_WORK.md](FUTURE_WORK.md) for planned next steps including cloud GPU comparisons, CI regression gating with Stormlog's benchmark harness, and additional leak patterns.

## Credits

Stormlog maintainers: Prince Agyei Tuffour, Silas Asamoah, Derrick Dwamena.

- [stormlog on PyPI](https://pypi.org/project/stormlog/)
- [stormlog on GitHub](https://github.com/Silas-Asamoah/stormlog)
- [Stormlog tutorial](https://github.com/Silas-Asamoah/stormlog_tutorial) (the methodology inspiration for this repo)

## License

MIT. See [LICENSE](LICENSE).
