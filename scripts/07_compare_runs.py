"""Compare all runs and generate reports/comparison.md."""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

ARTIFACTS_DIR = "artifacts"
REPORTS_DIR = "reports"

RUNS = [
    "baseline",
    "leak_01_leaky", "leak_01_fixed",
    "leak_02_leaky", "leak_02_fixed",
    "leak_03_leaky", "leak_03_fixed",
    "leak_04_leaky", "leak_04_fixed",
]

LEAK_PAIRS = [
    ("leak_01", "Forward Hook Activations"),
    ("leak_02", "Missing zero_grad"),
    ("leak_03", "Device Tensor Retention"),
    ("leak_04", "Autocast Scope"),
]


def load_metrics(run_name):
    path = os.path.join(ARTIFACTS_DIR, run_name, "metrics.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # Load all metrics
    metrics = {}
    for run in RUNS:
        m = load_metrics(run)
        if m:
            metrics[run] = m
        else:
            print(f"  Warning: no metrics for {run}")

    if not metrics:
        print("No metrics found. Run the training scripts first.")
        return

    # Build comparison table
    lines = []
    lines.append("# Stormlog Leaks Lab -- Comparison Report\n")
    lines.append(f"Generated from artifacts in `{ARTIFACTS_DIR}/`.\n")

    # Summary table
    lines.append("## All Runs\n")
    lines.append("| Run | Peak (MB) | Slope (MB/s) | Val Acc | Wall (s) |")
    lines.append("|-----|-----------|-------------|---------|----------|")
    for run in RUNS:
        if run in metrics:
            m = metrics[run]
            lines.append(
                f"| {run} | {m['peak_allocated_mb']:.1f} | "
                f"{m['allocated_slope_mb_per_s']:.4f} | "
                f"{m['final_val_accuracy']:.4f} | "
                f"{m['wall_clock_seconds']:.1f} |"
            )
    lines.append("")

    # Leak-by-leak comparison
    lines.append("## Leak-by-Leak Comparison\n")
    lines.append("| Leak | Leaky Peak (MB) | Fixed Peak (MB) | Ratio | Fixed Acc | Baseline Acc |")
    lines.append("|------|----------------|----------------|-------|-----------|-------------|")

    baseline_acc = metrics.get("baseline", {}).get("final_val_accuracy", 0)

    for prefix, name in LEAK_PAIRS:
        leaky_key = f"{prefix}_leaky"
        fixed_key = f"{prefix}_fixed"
        if leaky_key in metrics and fixed_key in metrics:
            lm = metrics[leaky_key]
            fm = metrics[fixed_key]
            ratio = lm["peak_allocated_mb"] / max(fm["peak_allocated_mb"], 0.01)
            lines.append(
                f"| {name} | {lm['peak_allocated_mb']:.1f} | "
                f"{fm['peak_allocated_mb']:.1f} | "
                f"{ratio:.2f}x | "
                f"{fm['final_val_accuracy']:.4f} | "
                f"{baseline_acc:.4f} |"
            )
    lines.append("")

    # Acceptance criteria check
    lines.append("## Acceptance Criteria\n")
    all_pass = True
    for prefix, name in LEAK_PAIRS:
        leaky_key = f"{prefix}_leaky"
        fixed_key = f"{prefix}_fixed"
        if leaky_key in metrics and fixed_key in metrics:
            lm = metrics[leaky_key]
            fm = metrics[fixed_key]
            ratio = lm["peak_allocated_mb"] / max(fm["peak_allocated_mb"], 0.01)
            ratio_pass = ratio >= 1.5
            acc_diff = abs(fm["final_val_accuracy"] - baseline_acc)
            acc_pass = acc_diff <= 0.05  # within 5 pct points (generous for 10k samples)

            status_ratio = "PASS" if ratio_pass else "FAIL"
            status_acc = "PASS" if acc_pass else "FAIL"
            lines.append(f"- **{name}**: ratio={ratio:.2f}x [{status_ratio}], "
                        f"fixed acc diff={acc_diff:.4f} [{status_acc}]")
            if not ratio_pass or not acc_pass:
                all_pass = False

    lines.append("")
    if all_pass:
        lines.append("**All acceptance criteria met.**\n")
    else:
        lines.append("**Some acceptance criteria NOT met.** Review the failed items above.\n")

    report = "\n".join(lines)

    # Write report
    report_path = os.path.join(REPORTS_DIR, "comparison.md")
    with open(report_path, "w") as f:
        f.write(report)

    print(report)
    print(f"\nReport written to {report_path}")


if __name__ == "__main__":
    main()
