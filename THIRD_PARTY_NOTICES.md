# Third-Party Notices

This repository adapts code and training recipes from several open-source
projects. Each component below lists its source, its upstream license, and what
was adapted here. The repository as a whole is released under the MIT License
(see `LICENSE`); the components below remain under their own terms.

Status legend: **present** = adapted code is in the tree now; **planned** =
component is described by the paper and scheduled by the implementation plan but
not yet added (this file is updated as those tasks land).

---

## Lovász-Softmax loss — present

- **Source:** M. Berman, A. R. Triki, M. B. Blaschko, "The Lovász-Softmax loss:
  A tractable surrogate for the optimization of the intersection-over-union
  measure in neural networks", CVPR 2018. Reference implementation released by
  the authors.
- **Upstream license:** MIT.
- **Used in:** `experiments/s3dis/models/lovasz_losses.py`.
- **What was adapted:** the Lovász-extension gradient construction
  (`_lovasz_grad`) and the per-class softmax surrogate. Tensor plumbing was
  adapted for the ASP segmentor; the mathematical construction is unchanged.

## DGCNN / EdgeConv operator — present

- **Source:** Y. Wang et al., "Dynamic Graph CNN for Learning on Point Clouds",
  ACM TOG 2019 (DGCNN).
- **Upstream license:** MIT.
- **Used in:** `experiments/s3dis/models/encoder.py`,
  `experiments/shapenetpart/models/encoder.py` (and, once shared, the common
  encoder package).
- **What was adapted:** the EdgeConv edge-feature construction
  `h_i - h_j || h_i` over a k-NN graph followed by a max over neighbours. The
  spiking / analog wrappers around it are original to this work.

## PointNet / PointNet++ grouping — present

- **Source:** C. R. Qi et al., "PointNet" (CVPR 2017) and "PointNet++"
  (NeurIPS 2017).
- **Upstream license:** MIT (PointNet), MIT (PointNet++ reference ports).
- **Used in:** point grouping / farthest-point-sampling and ball-query style
  neighbourhood construction across the point-cloud experiments.
- **What was adapted:** the FPS + grouping pattern (set abstraction). The
  implementations here are re-derived in pure PyTorch rather than copied.

## Spiking Point Mamba (SPM) selective-scan mixer — planned

- **Source:** Wu et al., "Spiking Point Mamba" (2025); selective-scan
  formulation of Gu & Dao, "Mamba" (2023).
- **Upstream license:** Apache-2.0 (SPM repository).
- **Will be used in:** `experiments/common/mixer.py` (implementation-plan T7).
- **What is adapted:** the *formulation* of the token-local gated recurrence
  `h_i = A(x_i) ⊙ h_{i-1} + B(x_i) ⊙ x_i`. Per the plan, no CUDA `mamba_ssm`
  kernels are vendored; a dependency-free pure-PyTorch reference is written from
  the paper's Eq. (6). If any SPM source is later vendored verbatim, this entry
  and the top-level license choice will be revisited (Apache-2.0 compatibility).

## DeiT training recipe — planned

- **Source:** H. Touvron et al., "Training data-efficient image transformers &
  distillation through attention" (DeiT), ICML 2021, and the `timm` library.
- **Upstream license:** Apache-2.0.
- **Will be used in:** `experiments/foveated_imagenet100/` (implementation-plan
  T19): RandAugment, mixup/CutMix, random erasing, stochastic depth, EMA.
- **What is adapted:** hyperparameters and the augmentation stack. If `timm` is
  added as a dependency it will be pinned in `requirements.txt`.
