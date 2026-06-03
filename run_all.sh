#!/usr/bin/env bash
# Run all training experiments end-to-end.
# Expected wall clock: ~12 min on Mac mini M4 (16 GB).
set -euo pipefail

PYTHON="${PYTHON:-.venv/bin/python}"

echo "=== Stormlog Leaks Lab ==="
echo "Python: $($PYTHON --version)"
START=$(date +%s)

echo ""
echo "--- Step 0: Verify environment ---"
$PYTHON scripts/00_verify_env.py

echo ""
echo "--- Step 1: Download data ---"
$PYTHON scripts/01_download_data.py

echo ""
echo "--- Step 2: Baseline training ---"
$PYTHON scripts/02_train_baseline.py

echo ""
echo "--- Step 3: Leak 1 (forward hooks) ---"
$PYTHON scripts/03_run_leak_01.py

echo ""
echo "--- Step 4: Leak 2 (missing zero_grad) ---"
$PYTHON scripts/04_run_leak_02.py

echo ""
echo "--- Step 5: Leak 3 (device tensor retention) ---"
$PYTHON scripts/05_run_leak_03.py

echo ""
echo "--- Step 6: Leak 4 (autocast scope) ---"
$PYTHON scripts/06_run_leak_04.py

echo ""
echo "--- Step 7: Leak 5 (optimizer state duplication) ---"
$PYTHON scripts/08_run_leak_05.py

echo ""
echo "--- Step 8: Leak 6 (grad accum scaler) ---"
$PYTHON scripts/09_run_leak_06.py

echo ""
echo "--- Step 9: Leak 7 (retained val outputs) ---"
$PYTHON scripts/10_run_leak_07.py

echo ""
echo "--- Step 10: Leak 8 (detached graph fragments) ---"
$PYTHON scripts/11_run_leak_08.py

echo ""
echo "--- Step 11: Compare runs ---"
$PYTHON scripts/07_compare_runs.py

END=$(date +%s)
ELAPSED=$((END - START))
MINUTES=$((ELAPSED / 60))
SECONDS=$((ELAPSED % 60))

echo ""
echo "=== Done in ${MINUTES}m ${SECONDS}s ==="
echo "Reports: reports/comparison.md"
echo "Artifacts: artifacts/"
