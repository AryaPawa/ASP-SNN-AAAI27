# ASP-SNN: Active Slice Perception with Spiking Neural Networks

This repository is the anonymous code archive for the accompanying AAAI-27
submission. It implements **Active Slice Perception (ASP)** — a spiking
point-cloud model that visits a cloud one region ("chunk") at a time under a
learned Slice-Selection Policy, accumulates evidence in leaky integrate-and-fire
neurons, and stops early under a **certified selective-risk guarantee**, at a
fraction of the energy of an equivalent analog network.

The archive contains the full method implementation, configurations for four
experiment families, a shared reproducibility toolchain, and 50 bundled
diagnostic checkpoints. Manuscript files and raw datasets are not included.

## What is in the method

- **Slice-Selection Policy** — the bilinear-tanh scorer
  `q_{t,m} = wᵀ tanh(W_u b_{t−1} + W_g g_m)` selects the next chunk from an
  8-dimensional geometry descriptor `g_m = [centroid; per-axis variance;
  max radial extent; ‖centroid‖]` (Eq. 3).
- **Two-level chunking** — a ball-query grouping into `G` group tokens, then a
  farthest-point assignment into `M` overlapping chunks (overlap factor 1.15).
- **Spiking backbone** — LIF neurons with a soft reset, learnable leak/threshold,
  an arctangent surrogate evaluated in fp32, and MPBN on the firing path (Eq. 1–2).
- **Certified early exit** — the exit threshold θ is *calibrated* on a held-out
  split by a split-conformal, Bentkus-UCB procedure (Theorem 2), never tuned on
  test; the output averages logits up to the stopping time.
- **Energy accounting** — a single Horowitz-constant model (E_MAC = 4.6 pJ,
  E_AC = 0.9 pJ) with the binary-input rule, regenerating the paper's efficiency
  table from code.

## Experiment families

| Folder | Task | Primary entry points |
| --- | --- | --- |
| [`experiments/modelnet`](experiments/modelnet) | ModelNet10 / ModelNet40 classification | `runners/run.py`, `runners/run_policy_order.py` |
| [`experiments/shapenetpart`](experiments/shapenetpart) | ShapeNetPart part segmentation | `train_shapenet.py`, `eval_shapenet.py` |
| [`experiments/s3dis`](experiments/s3dis) | S3DIS indoor semantic segmentation | `train_s3dis.py`, `eval_s3dis.py` |
| [`experiments/foveated_imagenet100`](experiments/foveated_imagenet100) | Foveated ImageNet-100 classification | `train_imagenet_foveater.py` |

Method components shared across experiments live in
[`experiments/common/`](experiments/common) (calibration certificate, energy
model). Each experiment folder has a focused README for its data layout,
configuration, and commands. `runners/run_policy_order.py` produces the
headline policy-order study (Table 2 / S10 / S11) with per-comparison
significance tests.

## Quickstart

```bash
# 1. Environment
bash setup.sh                       # conda env 'asp-snn' from environment.yml
conda activate asp-snn

# 2. Validate the archive (no datasets needed)
python tools/validate_repository.py
python tools/validate_diagnostic_weights.py     # loads all 50 checkpoints
python tools/validate_configs.py                # flags any unused config key

# 3. Dataset-free smoke tests (CPU, seconds each)
python experiments/s3dis/smoke_test.py
python experiments/shapenetpart/smoke_test.py
python experiments/foveated_imagenet100/smoke_test.py
cd experiments/modelnet && python tests/test_suite.py && cd ../..

# 4. A short real run on synthetic data
cd experiments/modelnet && python -m runners.run \
  --base configs/base/synthetic.yaml \
  --exp configs/ablations/A1_theta.yaml --seeds 0 --epochs 1 --device cpu
```

Prepare a real dataset with `python tools/download_datasets.py --all` (ModelNet
layout is documented in `experiments/modelnet/README.md`), then follow
`REPRODUCE.md`.

## Full verification suite

A single command runs every validator, unit-test suite, dataset-free smoke test,
and analytic report on CPU in a few minutes; a clean clone exits 0:

```bash
bash tools/run_all_checks.sh
```

This includes the executable pieces of the paper's claims — the conformal
certificate self-check, the Table S2 energy reproduction, and the Figure S7
phase boundary.

## Reproducing paper results

[`REPRODUCE.md`](REPRODUCE.md) maps **every** numbered table and figure to the
exact command, config, and expected value. Two results are reproducible on CPU
with no dataset:

```bash
cd experiments/modelnet
python report_energy.py --firing-rate 0.2445 --T 4   # Table S2: 58.19 mJ, α_sys 1.42
python report_phase_boundary.py                      # Figure S7: φ* ≈ 0.40 at κ=2.5
```

The datasets, seeds, and computing infrastructure used for the cluster runs are
documented in [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) and
[`docs/SEEDS.md`](docs/SEEDS.md); [`docs/PROVENANCE.md`](docs/PROVENANCE.md)
records which artifact backs each table and figure.

## Bundled diagnostics

The only shipped generated ML artifacts are 50 seed-0 ModelNet diagnostic
checkpoints with their JSON/CSV outputs, under
[`artifacts/source_diagnostics/`](artifacts/source_diagnostics). These are short
30-epoch runs at a small configuration, preserved for source traceability — not
the manuscript's headline results. They load strictly against the current code
(`tools/validate_diagnostic_weights.py`) because the archive keeps a legacy
compatibility path (dot-product scorer, 6-D descriptor, flat chunking) behind
config flags; the paper-faithful defaults are documented in
[`docs/PAPER_CODE_CROSSCHECK.md`](docs/PAPER_CODE_CROSSCHECK.md).

## Repository layout

```
ASP-SNN-AAAI27/
├── README.md, REPRODUCE.md, environment.yml, requirements*.txt, setup.sh
├── docs/            REPOSITORY_SCOPE, PAPER_CODE_CROSSCHECK, ENVIRONMENT,
│                    SEEDS, PROVENANCE, REPRODUCIBILITY_CHECKLIST, CLUSTER_RETRIEVAL_CHECKLIST
├── tools/           validate_repository, validate_configs, validate_diagnostic_weights,
│                    download_datasets, run_all_checks.sh
├── scripts/         smoke_train.sh
├── artifacts/       datasets/ (manifests), source_diagnostics/ (50 ckpts), cluster_runs/
└── experiments/     common/ + modelnet/ shapenetpart/ s3dis/ foveated_imagenet100/
```

## AAAI reproducibility

[`docs/REPRODUCIBILITY_CHECKLIST.md`](docs/REPRODUCIBILITY_CHECKLIST.md) answers
every item of the AAAI reproducibility checklist with a pointer to the file or
section that justifies it. Source code carries paper-referencing comments (the
repository validator *requires* them), seeds and randomness are documented, and
the computing infrastructure is specified.

## Citation and third-party code

Citation metadata is in [`CITATION.cff`](CITATION.cff) (author fields withheld
for double-blind review). Adapted third-party components — Lovász-Softmax
(Berman et al., CVPR 2018), DGCNN/EdgeConv, PointNet/++, the SPM selective-scan
formulation, and the DeiT recipe — are credited with their licenses in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
