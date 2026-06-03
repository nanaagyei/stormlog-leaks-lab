#!/usr/bin/env bash
# Run all leak experiments on CUDA (designed for JarvisLabs).
# JarvisLabs pytorch template has torch pre-installed.
set -euo pipefail

echo "=== Installing dependencies ==="
pip install stormlog[viz]==0.3.4 numpy matplotlib

echo ""
echo "=== Starting CUDA leak experiments ==="
python scripts/run_cuda_all.py

echo ""
echo "=== Done ==="
echo "Artifacts: artifacts/cuda/"
