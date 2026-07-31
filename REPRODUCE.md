# REPRODUCE.md — commands for every paper table and figure

This file maps each numbered result in the paper and supplementary to the exact
command that produces it, the config it uses, and the value it should produce.
Values tagged `[paper]` are the manuscript's measured targets (produced on the
H100/H200 clusters described in `docs/ENVIRONMENT.md`); running the command
below reproduces them up to seed-level variation.

All commands assume the environment from `setup.sh` and datasets prepared with
`python tools/download_datasets.py --all` (ModelNet layout: see
`experiments/modelnet/README.md`). Point-cloud runs default to three seeds
(`0 1 2`) and use the certified exit threshold from the held-out calibration
split — `theta` is never read from YAML at eval time.

## Classification — ModelNet (Table 1)

| Artifact | Command | Config | Expected |
|---|---|---|---|
| Table 1, ModelNet40 OA | `cd experiments/modelnet && python -m runners.run --base configs/base/modelnet40.yaml --exp configs/ablations/A1_theta.yaml --seeds 0 1 2` | `modelnet40.yaml` | 90.62 OA `[paper, Table 1]` |
| Table 1, ModelNet10 OA | `cd experiments/modelnet && python -m runners.run --base configs/base/modelnet10.yaml --exp configs/ablations/A1_theta.yaml --seeds 0 1 2` | `modelnet10.yaml` | 93.28 OA `[paper, Table 1]` |
| Table 1 / S1 param counts | `cd experiments/modelnet && python -c "import yaml;from asp.model import ASPConfig,ASPModel;m=ASPModel(ASPConfig.from_dict(yaml.safe_load(open('configs/base/modelnet40.yaml'))));print(sum(p.numel() for p in m.parameters()), m.ssp_param_count())"` | `modelnet40.yaml` | backbone / controller ratio, controller ≈ 2% `[paper, Table S1]` |

## Policy order and anytime curves (Table 2 / S10 / S11)

| Artifact | Command | Config | Expected |
|---|---|---|---|
| Table 2 / S10 / S11 (M=16) | `cd experiments/modelnet && python -m runners.run_policy_order --base configs/base/modelnet40_M16_ablation.yaml --exp configs/ablations/A5b_policy_M16.yaml --seeds 0 1 2` | `modelnet40_M16_ablation.yaml` | anytime curves; `learned > random > fps` beyond seed noise `[paper, Table S10]` |
| Significance of every gap | append `--test bootstrap` to the command above | — | per-`k` p-values and CIs in `significance.csv` |
| §J.3 controller off (`W_u=0`) | add `--set policy=geometry_only` | — | −1.46 pts vs learned `[paper, §J.3]` |
| §J.4 fixed order | add `--set policy=fixed` | — | 89.76 `[paper, §J.4]` |

## Certified selective risk (Theorem 2 / Table S12)

| Artifact | Command | Config | Expected |
|---|---|---|---|
| Certified UCBs, coverage | the `run_policy_order` command above emits `seed*_calibration.json` | `alpha_star=0.05, delta=0.05` | certified UCBs 5.0 / 4.8 / 4.1 / 3.5 %; coverage 81.2 → 61.5 % `[paper, Table S12]` |
| Certificate self-check | `cd experiments/common && python tests/test_calibration.py` | — | UCB coverage ≥ 1−δ; θ̂ empirical risk ≤ α⋆ |

## Energy accounting (Table S2, Figure S7)

| Artifact | Command | Expected |
|---|---|---|
| Table S2 (all rows) | `cd experiments/modelnet && python report_energy.py --firing-rate 0.2445 --T 4` | 24.15 / 20.88 / 1.29 / 5.75 / 5.89 / 0.23 mJ; total 58.19 mJ; α_sys 1.42, α_head 5.22 `[paper, Table S2]` |
| Figure S7 phase boundary | `cd experiments/modelnet && python report_phase_boundary.py` | φ⋆ ≈ 0.40 at κ=2.5 `[paper, Fig. S7]` |

## Segmentation and foveated

| Artifact | Command | Config | Expected |
|---|---|---|---|
| Table 3 / S9, S3DIS | `cd experiments/s3dis && python train_s3dis.py --config configs/s3dis_seg.yaml` | `s3dis_seg.yaml` | 48.50 mIoU `[paper, Table 3]` |
| Table S8, S3DIS per-class | `cd experiments/s3dis && python eval_s3dis.py --config configs/s3dis_seg.yaml --per_class --n_votes 1` | — | 13-class IoU table `[paper, Table S8]` |
| ShapeNetPart inst. mIoU | `cd experiments/shapenetpart && python train_shapenet.py --config configs/shapenet_seg.yaml` | `shapenet_seg.yaml` | 83.21 inst. mIoU `[paper]` |
| Tables S4–S7, foveated | `cd experiments/foveated_imagenet100 && python train_imagenet_foveater.py --config configs/imagenet_foveater.yaml` | `imagenet_foveater.yaml` | 79.58 (foveated) / 84.10 (control) `[paper, Tables S4–S7]` |

## Policy visitation traces (§D.4 / §J.2)

| Artifact | Command | Expected |
|---|---|---|
| Visitation statistics | `cd experiments/modelnet && python export_traces.py --config configs/base/modelnet40.yaml --ckpt <seed0.pt> <seed1.pt> <seed2.pt>` | 77.3 % cross-seed agreement, 6.2 % revisit, 93.8 % coverage `[paper, §J.2]` |

## Provenance

`docs/PROVENANCE.md` records, for every table and figure, which artifact backs
it and where it lives. The full CPU verification suite (validators, unit tests,
smoke tests, and the energy / phase-boundary reports) runs with:

```bash
bash tools/run_all_checks.sh
```
