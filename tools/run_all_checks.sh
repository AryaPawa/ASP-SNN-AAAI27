#!/bin/bash
# tools/run_all_checks.sh - Full CPU verification suite for the archive.
#
# Runs every validator, unit-test suite, dataset-free smoke test, and analytic
# report in the repository, on CPU, in a few minutes. A clean clone should exit
# 0. Override the interpreter with PYTHON=... if needed.
#
# Usage: bash tools/run_all_checks.sh

set -e
PY="${PYTHON:-python}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# The smoke runs below write generated artifacts under results/ (git-ignored).
# Clean any leftovers first so repository validation sees a clean tree, and
# again at the end so the suite is idempotent.
cleanup() { rm -rf experiments/modelnet/results; }
cleanup
trap cleanup EXIT

echo "== 1/12  repository validation =="
$PY tools/validate_repository.py

echo "== 2/12  config validation (informational) =="
$PY tools/validate_configs.py

echo "== 3/12  diagnostic checkpoint loading (50/50) =="
$PY tools/validate_diagnostic_weights.py

echo "== 4/12  ModelNet unit tests =="
( cd experiments/modelnet && $PY tests/test_suite.py )

echo "== 5/12  conformal calibration unit tests =="
( cd experiments/common && $PY tests/test_calibration.py )

echo "== 6/12  energy-model unit tests =="
( cd experiments/common && $PY tests/test_energy.py )

echo "== 7/12  ModelNet runner smoke (synthetic, 1 epoch) =="
( cd experiments/modelnet && $PY -m runners.run \
    --base configs/base/synthetic.yaml \
    --exp configs/ablations/A1_theta.yaml \
    --seeds 0 --epochs 1 --device cpu )

echo "== 8/12  policy-order runner smoke (synthetic, 1 epoch) =="
( cd experiments/modelnet && $PY -m runners.run_policy_order \
    --base configs/base/synthetic.yaml \
    --exp configs/ablations/A5b_policy_M16.yaml \
    --seeds 0 --epochs 1 --device cpu )

echo "== 9/12  S3DIS / ShapeNetPart / foveated smoke tests =="
$PY experiments/s3dis/smoke_test.py
$PY experiments/shapenetpart/smoke_test.py
$PY experiments/foveated_imagenet100/smoke_test.py

echo "== 10/12  Table S2 energy report =="
( cd experiments/modelnet && $PY report_energy.py --firing-rate 0.2445 --T 4 )

echo "== 11/12  Figure S7 phase boundary =="
( cd experiments/modelnet && $PY report_phase_boundary.py --no-plot )

echo "== 12/12  policy trace exporter self-test =="
( cd experiments/modelnet && $PY export_traces.py --self-test \
    --out results/traces_selftest )

echo ""
echo "============================================"
echo "  ALL CHECKS PASSED"
echo "============================================"
