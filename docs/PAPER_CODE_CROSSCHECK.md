# Paper/Code Cross-check

This document records the relationship between the retained code snapshots and
the anonymous manuscript.  It is deliberately conservative: an implementation
is marked as incomplete whenever the available configuration does not encode
the complete training recipe described in the paper or supplement.

| Experiment | Manuscript claim | Retained implementation | Review status |
| --- | --- | --- | --- |
| ModelNet10 / ModelNet40 | Point-cloud classification results with the reported full training recipe. | The retained classifier, ModelNet adapter, configs, and verification tools are runnable. The bundled source diagnostics use a 30-epoch, `d_model=128`, `d_ssp=64`, `k_slices=16` recipe and seed 0. | Not an exact reproduction; diagnostic artifacts only. |
| ShapeNetPart | Part-segmentation results. | The model, data pipeline, train/evaluation programs, and segmentation configuration are retained.  The available configuration uses a different simulation horizon from the detailed supplement. | Not an exact default reproduction. |
| S3DIS | Indoor semantic-segmentation results. | The model, data pipeline, train/evaluation programs, and S3DIS configurations are retained.  The available training file uses settings that differ from the teacher and crop/horizon recipe described in the supplement. | Not an exact default reproduction. |
| Foveated ImageNet-100 | Foveated classification and compute/accuracy comparisons. | The foveated model, ImageNet-style loader, configuration, and training entry point are retained.  The snapshot does not encode every augmentation, control, or optimization component listed in the supplement. | Partial implementation only. |

## What this means for reviewers

The archive is suitable for reading the retained implementations, inspecting
the available configurations, validating the bundled ModelNet source
diagnostics, and running smoke tests or source-level experiments after datasets
are supplied. It should not be interpreted as a claim that a single default
command reproduces every number, table, or energy comparison in the manuscript.

The diagnostic files record full-horizon accuracies of approximately 48.13%
for ModelNet10 and 39.91% for ModelNet40. They are bundled for source
traceability only and must not be represented as the manuscript results. No
approved-source checkpoints or numerical result files were available for
ShapeNetPart, S3DIS, or ImageNet-100. Those absences are documented rather than
filled with fabricated or substituted artifacts.

## Exclusions required by manuscript scope

The manuscript explicitly identifies one benchmark as not evaluated.  Its code
path, configuration, data adapter, and result artifacts are therefore not part
of this archive.  Other non-manuscript benchmark families are similarly
excluded.

## Flag-gated alignment changes (implementation plan)

The following behaviours are now paper-faithful by default, with the legacy
behaviour kept behind a flag so the 50 bundled seed-0 diagnostic checkpoints
still load and reproduce. The diagnostic base configs
(`artifacts/source_diagnostics/configs/`) pin the legacy flags.

| Aspect | Paper default | Legacy flag (diagnostics) | Task |
| --- | --- | --- | --- |
| Slice-Selection scorer | `score_form: tanh` — `q = w^T tanh(W_u b + W_g g)` (supp. B.2) | `score_form: dot` | T1 |
| Geometry descriptor | `geo_dim: 8` — Eq. (3) `[centroid; variance; max_radial; centroid_norm]` | `geo_dim: 6` (`[centroid; dist; spread; count]`) | T2 |
| Exit readout | `exit_readout: mean_prefix` — average logits up to `T_theta` | `exit_readout: last` | T11 |
| Chunking | `chunking: hierarchical` — two-level group→chunk (supp. B.2), `overlap_factor: 1.15` | `chunking: flat` (single-level FPS+kNN) | T3 |
| Calibration | `theta` certified on a held-out calib split (Theorem 2) | n/a (diagnostics are load-only) | T9/T10 |

Hierarchical chunking (T3/T4) produces the same `(slices, desc, anchors)`
interface as the flat path, so the model is agnostic to it, and the descriptor
is recomputed over each chunk's member points after augmentation (Prop. S15).
**Honest scope note:** the current implementation still encodes all `M` chunks
each forward pass; the full *lazy* two-level encoding the main paper describes
("no unselected region is encoded at all") lands with the EdgeConv chunk
encoder (T6) and the S3DIS `mask_unselected` work (T17e). Until then, selection
gates the output but not the encoder compute.

Descriptor channel semantics (Eq. 3, 8-D): index 0–2 centroid, 3–5 per-axis
variance, **index 6 max radial extent**, index 7 centroid distance from origin.
S3DIS (`s3dis/models/asp_segmentor.py`) sorts chunks by `geo[:, :, 6]`, i.e. by
max radial extent, which remains meaningful under this layout. S3DIS and
ShapeNetPart slicing (`compute_geo_torch`) already emit this exact 8-D layout;
only ModelNet was previously 6-D and is now aligned.

**Field rename (T29):** the per-theta field `risk_bound_thm1` (and its
`bound_satisfied` flag) was renamed to `lemma_s3_top_mass_identity` and the flag
dropped. That quantity is Lemma S3 rearranged (a deterministic top-mass
identity, explicitly *not* an error bound), not Theorem 2. The real error
certificate is the split-conformal UCB in `calibration.json` (T9). The **bundled
diagnostic result JSONs** under `artifacts/source_diagnostics/results/` predate
this rename and still carry the old `risk_bound_thm1` key; they are preserved
as-emitted and not rewritten.

For `policy: geometry_only`, the paper's §J.3 calls this `W_u = 0`; a literal
`W_u = 0` makes every score identical and the argmax degenerate, so the learned
`static_key` is the meaningful realisation of that ablation (see `ssp.py`).

## Undisclosed ShapeNetPart components (T31)

`experiments/shapenetpart/configs/shapenet_seg.yaml` enables four components that
the main paper does not describe: `use_multiscale` (a fine encoder at 64 slices x
32 points), `use_boundary_aware` (a boundary head with `bnd_loss_weight: 0.1`),
`use_soft_fp` (soft farthest-point sampling), and `seg_head_type: spiking`
(a spiking segmentation head at `seg_head_T: 2`). The main paper describes a
single-scale chunking. These are not disabled silently: they are flagged in
`PAPER_EDITS.md` (#5) for the authors to either describe or remove, and a
paper-faithful variant with all four off is provided as
`shapenet_seg_disclosed.yaml` (TODO(owner): confirm whether 83.21 inst. mIoU is
reachable without them).

## Configuration references

- ModelNet: `experiments/modelnet/configs/`
- ShapeNetPart: `experiments/shapenetpart/configs/shapenet_seg.yaml`
- S3DIS: `experiments/s3dis/configs/s3dis_seg.yaml`
- Foveated ImageNet-100:
  `experiments/foveated_imagenet100/configs/imagenet_foveater.yaml`

The configuration files are preserved as available source artifacts, not
retroactively rewritten to imply unsupported result reproduction.
