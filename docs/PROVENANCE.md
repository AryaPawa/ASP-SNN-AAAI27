# Provenance Manifest

This table answers, for every numbered table and figure in the paper and
supplementary: **what the value is, where it came from, whether it is shipped in
this repository, and how a reviewer can regenerate it.**

Rules (see `PLAN` §0.1): every value here is tagged `[paper]` (transcribed from
the manuscript, measured on the cluster), `[measured]` (produced by a run in
this repo, with the command), or `TODO(owner)` (not yet available). No
`[paper]` value is ever written into a generated-output file
(`artifacts/cluster_runs/*/summary.json`, `rows.csv`, …); those hold only real
emitted output. `TODO(owner)` is an acceptable cell here; a blank cell is not.

"Shipped here?" values:
- **diagnostic** — a related but *not headline* artifact is in
  `artifacts/source_diagnostics/` (seed-0, 30-epoch, small config).
- **not shipped (cluster)** — the run lives on the cluster; retrieve via
  `docs/CLUSTER_RETRIEVAL_CHECKLIST.md` into `artifacts/cluster_runs/`.
- **regenerable (CPU)** — no cluster needed; the command in the last column
  reproduces it locally.

| Paper artifact | Value | Source | Shipped here? | Regenerable by |
|---|---|---|---|---|
| Table 1, ModelNet10 OA | 93.28 `[paper]` | cluster, 3 seeds | not shipped (cluster) → `artifacts/cluster_runs/modelnet/table1/` | `REPRODUCE.md` (Table 1, MN10) |
| Table 1, ModelNet40 OA | 90.62 `[paper]` | cluster, 3 seeds | not shipped (cluster) | `REPRODUCE.md` (Table 1, MN40) |
| Table 1/S1, backbone params | 5.97 M / 18.75 M `[paper]` | analytic | regenerable (CPU) | `tools/check_param_counts.py` (T8) |
| Table 1/S1, controller params | 0.12 M (2.0%) / 0.23 M (1.2%) `[paper]` | analytic | regenerable (CPU) | `tools/check_param_counts.py` (T8) |
| Table 2 / S10 / S11, learned k=1 (M=16) | 56.08 ± 0.34 `[paper]` | cluster, 3 seeds | not shipped (cluster) | `REPRODUCE.md` (Table 2) |
| Table 2 / S10 / S11, full curve | see Table S10 `[paper]` | cluster, 3 seeds | not shipped (cluster) | `runners/run_policy_order.py` |
| Table S12, certified UCB @ θ=0.55 (M=4) | 5.0 / 4.8 % `[paper]` | cluster calib split, n=1,232 | TODO(owner) | `runners/calibrate.py` (T9) |
| Table S12, certified UCB @ θ=0.30 (M=16) | 4.1 / 3.5 % `[paper]` | cluster calib split, n=1,232 | TODO(owner) | `runners/calibrate.py` (T9) |
| Table S12, coverage range | 81.2 → 61.5 % `[paper]` | cluster calib split | TODO(owner) | `runners/calibrate.py` (T9) |
| Table S2, ASP total | 17.93 G / 58.19 mJ `[paper]` | analytic, from measured firing rate | regenerable (CPU) | `experiments/modelnet/report_energy.py` (T13) |
| Table S2, α_head / α_sys | 5.22× / 1.42× `[paper]` | analytic | regenerable (CPU) | `experiments/modelnet/report_energy.py` (T13) |
| Figure S7, phase boundary φ⋆ | ≈ 0.40 at κ=2.5 `[paper]` | analytic (Prop. S25) | regenerable (CPU) | `experiments/modelnet/report_phase_boundary.py` (T13) |
| Figure S7, operating point | a=9.12, λ=0.2445, φ=0.96 `[paper]` | cluster measurement | not shipped (cluster) | firing-rate log (retrieve) |
| Theorem 3, prefix/stream identity | exact zero `[paper]` | analytic | regenerable (CPU) | `experiments/modelnet/verify_streaming.py` (T7) |
| §J.2, cross-seed agreement / revisit / coverage | 77.3 % / 6.2 % / 93.8 % `[paper]` | cluster, 3 seeds | TODO(owner) | `experiments/modelnet/export_traces.py` (T25) |
| §J.3, `W_u=0` (geometry-only) delta | −1.46 pts `[paper]` | cluster, 3 seeds | not shipped (cluster) | `--set policy=geometry_only` |
| §J.4, fixed-order control | 89.76 `[paper]` | cluster, 3 seeds | not shipped (cluster) | `--set policy=fixed` |
| §J.12, 5.5 M config OA | 91.96 `[paper]` | cluster | not shipped (cluster) | `REPRODUCE.md` (see PAPER_EDITS #7) |
| Table 3 / S9, S3DIS A0 (PointNet, T=6) | 47.22 mIoU `[paper]` | cluster | not shipped (cluster) | `train_s3dis.py --config configs/s3dis_A0.yaml` (T17) |
| Table 3 / S9, S3DIS A1 | 47.65 mIoU `[paper]` | cluster | not shipped (cluster) | `configs/s3dis_A1.yaml` (T17) |
| Table 3 / S9, S3DIS A2 | 48.05 mIoU `[paper]` | cluster | not shipped (cluster) | `configs/s3dis_A2.yaml` (T17) |
| Table 3 / S9, S3DIS A3 (DGCNN, T=10) | 48.50 mIoU `[paper]` | cluster | not shipped (cluster) | `configs/s3dis_A3.yaml` (T17) |
| Table S8, S3DIS per-class IoU | 13-class table `[paper]` | cluster | not shipped (cluster) | `eval_s3dis.py --per_class --n_votes 1` |
| ShapeNetPart, instance mIoU | 83.21 `[paper]` | cluster | not shipped (cluster) | `train_shapenet.py` |
| Tables S4–S7, foveated control OA | 84.10 `[paper]` | cluster | not shipped (cluster) | `train_imagenet_foveater.py` + control (T18) |
| Tables S4–S7, foveated model OA | 79.58 `[paper]` | cluster | not shipped (cluster) | `train_imagenet_foveater.py` (T19) |
| Tables S4–S7, param counts | 4,699,108 / 4,698,340 (Δ768) `[paper]` | analytic | regenerable (CPU) | `tools/check_param_counts.py` (T18) |
| Table S7, control MACs | 1.2027 G `[paper]` | analytic + hooks | regenerable (CPU) | `experiments/foveated_imagenet100/report_macs.py` (T18) |
| Table S3, synthetic audits | M=16, D=64 synthetic `[paper]` | cluster synthetic run | TODO(owner) | audit script |
| Bundled ModelNet diagnostics (50 ckpts) | seed-0, 30-epoch, small config `[measured]` | this repo | diagnostic — `artifacts/source_diagnostics/` | `tools/validate_diagnostic_weights.py` |

## Notes

- The 50 bundled diagnostic checkpoints are the only generated ML artifacts
  shipped today. They are **not** any headline result and must not be presented
  as the method's accuracy (see `artifacts/source_diagnostics/README.md`).
- Rows marked "regenerable (CPU)" require no cluster access and are the fastest
  wins for reviewer trust; several are added by later implementation-plan tasks
  (T7, T8, T13, T18) and their commands land in `REPRODUCE.md`.
- As cluster runs are retrieved, change the "Shipped here?" cell to the landed
  path under `artifacts/cluster_runs/` and add the `[measured]` value to
  `REPRODUCE.md`'s "Verified here" column.
