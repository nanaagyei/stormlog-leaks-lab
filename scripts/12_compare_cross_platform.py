"""Cross-platform comparison: MPS vs CUDA.

Reads metrics from artifacts/ (MPS) and artifacts/cuda/ (CUDA) and
generates a side-by-side comparison report answering the key question:
"Is this leak visible on CUDA or silent?"
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

MPS_DIR = "artifacts"
CUDA_DIR = os.path.join("artifacts", "cuda")
REPORTS_DIR = "reports"

LEAK_PAIRS = [
    ("leak_01", "Forward Hook Activations"),
    ("leak_02", "Missing zero_grad"),
    ("leak_03", "Device Tensor Retention"),
    ("leak_04", "Autocast Scope"),
    ("leak_05", "Optimizer State Duplication"),
    ("leak_06", "Gradient Accumulation Scaler"),
    ("leak_07", "Retained Validation Outputs"),
    ("leak_08", "Detached Graph Fragments"),
]

SLOPE_THRESHOLD = 0.5  # MB/s -- slopes above this indicate a visible leak


def load_metrics(base_dir, run_name):
    path = os.path.join(base_dir, run_name, "metrics.json")
    if not os.path.exists(path):
        # Check if there's an OOM directory with dump files (run crashed)
        oom_dir = os.path.join(base_dir, run_name, "oom")
        if os.path.exists(oom_dir) and any(
            entry for entry in os.listdir(oom_dir) if entry.startswith("oom_dump")
        ):
            return {"_oom": True, "peak_allocated_mb": None, "allocated_slope_mb_per_s": None}
        return None
    with open(path) as f:
        return json.load(f)


def classify_visibility(mps_slope, cuda_slope, mps_ratio=None, cuda_ratio=None):
    """Classify leak visibility across platforms.

    Uses slope as primary signal, but also checks ratio to catch cases
    where CUDA's caching allocator masks the leak despite a positive slope
    (e.g., ratio < 1.2x means the leak is effectively invisible).
    """
    mps_visible = abs(mps_slope) > SLOPE_THRESHOLD and (mps_ratio is None or mps_ratio >= 1.2)
    cuda_visible = abs(cuda_slope) > SLOPE_THRESHOLD and (cuda_ratio is None or cuda_ratio >= 1.2)
    if mps_visible and cuda_visible:
        return "Visible on both"
    elif mps_visible:
        return "MPS-only (CUDA allocator masks it)"
    elif cuda_visible:
        return "CUDA-only"
    else:
        return "Silent on both"


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # Check for data availability
    mps_baseline = load_metrics(MPS_DIR, "baseline")
    cuda_baseline = load_metrics(CUDA_DIR, "baseline")

    if not mps_baseline:
        print("No MPS baseline found. Run 'bash run_all.sh' locally first.")
    if not cuda_baseline:
        print("No CUDA baseline found. Run CUDA experiments on JarvisLabs first.")
    if not mps_baseline and not cuda_baseline:
        return

    lines = []
    lines.append("# Cross-Platform Comparison: MPS vs CUDA\n")
    lines.append("Does CUDA's caching allocator mask leaks that MPS exposes?\n")

    # Baseline comparison
    lines.append("## Baseline\n")
    lines.append("| Metric | MPS | CUDA |")
    lines.append("|--------|-----|------|")
    for metric in ["peak_allocated_mb", "allocated_slope_mb_per_s", "final_val_accuracy", "wall_clock_seconds"]:
        mps_val = mps_baseline.get(metric, "N/A") if mps_baseline else "N/A"
        cuda_val = cuda_baseline.get(metric, "N/A") if cuda_baseline else "N/A"
        label = metric.replace("_", " ").title()
        if isinstance(mps_val, float):
            mps_val = f"{mps_val:.4f}" if "accuracy" in metric or "slope" in metric else f"{mps_val:.1f}"
        if isinstance(cuda_val, float):
            cuda_val = f"{cuda_val:.4f}" if "accuracy" in metric or "slope" in metric else f"{cuda_val:.1f}"
        lines.append(f"| {label} | {mps_val} | {cuda_val} |")
    lines.append("")

    # Per-leak comparison
    lines.append("## Leak-by-Leak Comparison\n")
    lines.append(
        "| Leak | MPS Peak (MB) | CUDA Peak (MB) | MPS Ratio | CUDA Ratio | "
        "MPS Slope | CUDA Slope | Visibility |"
    )
    lines.append(
        "|------|--------------|----------------|-----------|------------|"
        "----------|------------|------------|"
    )

    visibility_summary = []

    for prefix, name in LEAK_PAIRS:
        mps_leaky = load_metrics(MPS_DIR, f"{prefix}_leaky")
        mps_fixed = load_metrics(MPS_DIR, f"{prefix}_fixed")
        cuda_leaky = load_metrics(CUDA_DIR, f"{prefix}_leaky")
        cuda_fixed = load_metrics(CUDA_DIR, f"{prefix}_fixed")

        # Check for OOM on either backend
        mps_oom = mps_leaky and mps_leaky.get("_oom", False)
        cuda_oom = cuda_leaky and cuda_leaky.get("_oom", False)

        # MPS metrics
        mps_ratio_val = None
        cuda_ratio_val = None
        if mps_oom:
            mps_peak = "OOM"
            mps_ratio_str = "OOM"
            mps_slope = "OOM"
            mps_slope_val = float("inf")
        elif mps_leaky and mps_fixed and not mps_leaky.get("_oom"):
            mps_peak = f"{mps_leaky['peak_allocated_mb']:.1f}"
            mps_ratio_val = mps_leaky["peak_allocated_mb"] / max(mps_fixed["peak_allocated_mb"], 0.01)
            mps_ratio_str = f"{mps_ratio_val:.2f}x"
            mps_slope = f"{mps_leaky['allocated_slope_mb_per_s']:.4f}"
            mps_slope_val = mps_leaky["allocated_slope_mb_per_s"]
        else:
            mps_peak = mps_ratio_str = mps_slope = "N/A"
            mps_slope_val = 0.0

        # CUDA metrics
        if cuda_oom:
            cuda_peak = "OOM"
            cuda_ratio_str = "OOM"
            cuda_slope = "OOM"
            cuda_slope_val = float("inf")
        elif cuda_leaky and cuda_fixed and not cuda_leaky.get("_oom"):
            cuda_peak = f"{cuda_leaky['peak_allocated_mb']:.1f}"
            cuda_ratio_val = cuda_leaky["peak_allocated_mb"] / max(cuda_fixed["peak_allocated_mb"], 0.01)
            cuda_ratio_str = f"{cuda_ratio_val:.2f}x"
            cuda_slope = f"{cuda_leaky['allocated_slope_mb_per_s']:.4f}"
            cuda_slope_val = cuda_leaky["allocated_slope_mb_per_s"]
        else:
            cuda_peak = cuda_ratio_str = cuda_slope = "N/A"
            cuda_slope_val = 0.0

        # Visibility classification
        if mps_oom or cuda_oom:
            if mps_oom and cuda_oom:
                visibility = "OOM on both"
            elif cuda_oom:
                visibility = "OOM on CUDA (most severe leak)"
            else:
                visibility = "OOM on MPS"
        elif mps_leaky and cuda_leaky:
            visibility = classify_visibility(mps_slope_val, cuda_slope_val,
                                             mps_ratio_val, cuda_ratio_val)
        elif mps_leaky:
            visibility = "MPS data only"
        elif cuda_leaky:
            visibility = "CUDA data only"
        else:
            visibility = "No data"

        visibility_summary.append((name, visibility))

        lines.append(
            f"| {name} | {mps_peak} | {cuda_peak} | {mps_ratio_str} | {cuda_ratio_str} | "
            f"{mps_slope} | {cuda_slope} | {visibility} |"
        )

    lines.append("")

    # Visibility summary
    lines.append("## Visibility Summary\n")
    lines.append("Does CUDA's caching allocator mask each leak pattern?\n")
    for name, vis in visibility_summary:
        icon = {
            "Visible on both": "**Both**",
            "MPS-only (CUDA allocator masks it)": "**MPS-only**",
            "CUDA-only": "**CUDA-only**",
            "Silent on both": "**Silent**",
            "OOM on CUDA (most severe leak)": "**OOM**",
            "OOM on both": "**OOM**",
            "OOM on MPS": "**OOM**",
        }.get(vis, vis)
        lines.append(f"- **{name}**: {icon} -- {vis}")
    lines.append("")

    # Key findings
    lines.append("## Key Findings\n")
    mps_only = [n for n, v in visibility_summary if "MPS-only" in v]
    both = [n for n, v in visibility_summary if v == "Visible on both"]
    silent = [n for n, v in visibility_summary if "Silent" in v]
    oom = [n for n, v in visibility_summary if "OOM" in v]

    if oom:
        lines.append(f"**Catastrophic leaks ({len(oom)}):** {', '.join(oom)}")
        lines.append("")
        lines.append("These leaks caused an out-of-memory crash on at least one backend. "
                     "They are the most severe patterns in the catalog -- they don't just "
                     "waste memory, they kill the training process.\n")

    if mps_only:
        lines.append(f"**Leaks masked by CUDA's allocator ({len(mps_only)}):** "
                     f"{', '.join(mps_only)}")
        lines.append("")
        lines.append("These leaks produce clear memory growth on MPS but are hidden "
                     "by CUDA's caching allocator. The allocator reuses previously freed "
                     "blocks, so `memory_allocated` stays flat even though the application "
                     "is leaking. This is the core thesis of the leaks lab: profiling on "
                     "MPS reveals bugs that CUDA would hide.\n")

    if both:
        lines.append(f"**Leaks visible on both backends ({len(both)}):** "
                     f"{', '.join(both)}")
        lines.append("")
        lines.append("These leaks are severe enough to overwhelm even CUDA's caching "
                     "allocator. They will cause OOM on any backend given enough time.\n")

    if silent:
        lines.append(f"**Leaks silent on both backends ({len(silent)}):** "
                     f"{', '.join(silent)}")
        lines.append("")
        lines.append("These patterns did not produce measurable memory growth on either "
                     "backend at the current training scale.\n")

    # Recommendations
    lines.append("## Recommendations\n")
    lines.append("1. **Profile on MPS first** -- Apple Silicon's direct allocator "
                "exposes leaks that CUDA's caching allocator masks.")
    lines.append("2. **Validate on CUDA** -- Confirm that leaks visible on MPS "
                "are real bugs (not MPS-specific artifacts) by checking if the "
                "fixed version runs correctly on both backends.")
    lines.append("3. **Use Stormlog's slope metric** -- Peak memory alone is not "
                "sufficient; the allocated memory slope (MB/s) is the most "
                "reliable indicator of ongoing leaks across backends.")
    lines.append("")

    report = "\n".join(lines)
    report_path = os.path.join(REPORTS_DIR, "cross_platform_comparison.md")
    with open(report_path, "w") as f:
        f.write(report)

    print(report)
    print(f"\nReport written to {report_path}")


if __name__ == "__main__":
    main()
