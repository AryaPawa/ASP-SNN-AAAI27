#!/bin/bash
# setup.sh - One-command environment setup for ASP-SNN.
# Ported/scrubbed under implementation-plan T26.
# Usage: bash setup.sh

set -e

echo "============================================"
echo "  ASP-SNN Environment Setup"
echo "============================================"

if conda info --envs | grep -q "asp-snn"; then
    echo "[Setup] Environment 'asp-snn' already exists - updating ..."
    conda env update -f environment.yml --prune
else
    echo "[Setup] Creating conda environment 'asp-snn' ..."
    conda env create -f environment.yml
fi

echo ""
echo "[Setup] Activating environment ..."
eval "$(conda shell.bash hook)"
conda activate asp-snn

echo "[Setup] Verifying PyTorch ..."
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"
if python -c "import torch; import sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)}')"
else
    echo "[Setup] NOTE: CUDA not available - CPU-only mode. Smoke tests still run;"
    echo "        full training expects a CUDA GPU (see docs/ENVIRONMENT.md)."
fi

echo ""
echo "[Setup] Creating directories ..."
mkdir -p checkpoints logs data

echo ""
echo "============================================"
echo "  Setup complete. Next steps:"
echo "    conda activate asp-snn"
echo "    python tools/validate_repository.py"
echo "    python tools/download_datasets.py --all"
echo "============================================"
