#!/bin/bash
# scripts/smoke_train.sh - Run a 1-2 epoch training pass with tiny overrides on
# each in-scope experiment to verify the full pipeline (data -> model -> loss ->
# backward -> checkpoint). Ported/scrubbed under implementation-plan T26.
#
# Requires the datasets to be present (see tools/download_datasets.py). For a
# dataset-free check, run the per-experiment smoke_test.py files instead.
#
# Usage: bash scripts/smoke_train.sh

set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
echo "============================================"
echo "  ASP-SNN smoke training (few epochs each)"
echo "============================================"

echo ""
echo "[1/3] ShapeNetPart ..."
cd "$ROOT/experiments/shapenetpart"
python train_shapenet.py --config configs/shapenet_seg.yaml \
    --set epochs=2 batch_size=4 num_workers=0 eval_interval=1

echo ""
echo "[2/3] S3DIS ..."
cd "$ROOT/experiments/s3dis"
python train_s3dis.py --config configs/s3dis_seg.yaml \
    --set epochs=2 batch_size=4 num_workers=0 eval_interval=1

echo ""
echo "[3/3] Foveated ImageNet-100 ..."
cd "$ROOT/experiments/foveated_imagenet100"
python train_imagenet_foveater.py --config configs/imagenet_foveater.yaml \
    --set smoke=true epochs=1 batch_size=2 num_workers=0

echo ""
echo "============================================"
echo "  All smoke training runs completed."
echo "============================================"
