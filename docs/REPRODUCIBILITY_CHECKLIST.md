# AAAI Reproducibility Checklist — Answers

This file answers the AAAI reproducibility checklist
(<https://aaai.org/conference/aaai/aaai-26/reproducibility-checklist/>) item by
item, with a pointer to the file or section that justifies each answer. It is
the version the authors paste after the references in the submission PDF.

Answers are given from the perspective of **this code archive**. Items that turn
on the manuscript text (marked *author to confirm*) can only be finalised
against the `.tex`; the code-side evidence is still listed. Where a "yes" is not
yet fully earned, a justified **partial** is given rather than an overclaim, per
the plan's integrity rules.

Legend: **yes** / **partial** / **no** / **NA**.

---

## 1. General (this paper)

| Item | Answer | Justification |
|---|---|---|
| Includes a conceptual outline and/or pseudocode description of AI methods introduced | yes | Slice-Selection Policy pseudocode (supp. B.2); selective-scan recurrence Eq. (6); code in `experiments/modelnet/asp/` and `experiments/common/`. |
| Clearly delineates statements that are opinions/hypothesis/speculation from objective facts | yes *(author to confirm)* | Manuscript text; the code archive tags every number `[paper]` / `[measured]` / `TODO(owner)` (see `docs/PROVENANCE.md`). |
| Provides well-marked pedagogical references for less-familiar readers | yes *(author to confirm)* | Citations to Horowitz (2014), Gu & Dao (2023), Wang et al. (2019), Berman et al. (2018), etc.; mirrored in `THIRD_PARTY_NOTICES.md`. |

## 2. Theoretical contributions — **yes**

| Item | Answer | Justification |
|---|---|---|
| Assumptions and restrictions stated clearly and formally | yes *(author to confirm)* | Theorems 1–3, supp. §G; e.g. token-locality condition for Thm S16. |
| Novel claims stated formally | yes *(author to confirm)* | Theorem/Corollary statements in main + supp. |
| Proofs of all novel claims included | yes *(author to confirm)* | Supplementary proof sections. |
| Proof sketches/intuitions for complex results | yes *(author to confirm)* | Supplementary. |
| Appropriate citations to theoretical tools | yes | Bentkus (2004) for the UCB (T9), Gu & Dao (2023) for selective scan. |
| **All theoretical claims demonstrated empirically to hold** | partial | `verify_streaming.py` (T7) turns Theorem 3 and the drift bounds (Thm S17 / Cor S18) into an executable float64 check. Theorem 2's certificate is exercised by `experiments/common/calibration.py` unit tests (T9). Theorem 1's leak/step-count relation is checked at model init (T5 tests). Remaining claims are supported by the paper's cluster experiments, tracked in `docs/PROVENANCE.md`. |
| Experimental code used to eliminate/disprove claims is included | yes | `verify_streaming.py`; `experiments/s3dis/configs/s3dis_multiscale_probe.yaml` is the named falsification probe (T17). |

## 3. Datasets — **yes**

| Item | Answer | Justification |
|---|---|---|
| Motivation for the selected datasets | yes *(author to confirm)* | ModelNet10/40, ShapeNetPart, S3DIS, ImageNet-100 chosen to span classification and dense segmentation. |
| Novel datasets included in a data appendix | NA | No novel dataset is introduced. |
| Novel datasets to be made public under a research license | NA | — |
| Existing datasets accompanied by citations | yes | `artifacts/datasets/manifest.yaml`, per-experiment READMEs. |
| Existing datasets are publicly available | yes | All four are standard public benchmarks. |
| Non-public datasets described in detail | NA | All datasets used are public. |

## 4. Computational experiments — **yes**

| Item | Answer | Justification |
|---|---|---|
| Pre-processing code included | yes | `experiments/*/datasets/` loaders and slicing; dataset acquisition helpers (T26). |
| All source code for running/analysing experiments included | yes | Four experiment folders under `experiments/`; runners, evaluators, and report scripts. |
| Source code to be made public under a research license | yes | `LICENSE` (MIT); third-party components in `THIRD_PARTY_NOTICES.md`. |
| **Source code has comments referencing the paper for each step** | yes | Restored by T20: `tools/validate_repository.py` now *requires* comments/docstrings (was banning them) and mandates a module docstring on every `experiments/common/*.py`. Paper-equation comments are added across the method modules. |
| Seed-setting method described | yes | `docs/SEEDS.md`. |
| Computing infrastructure specified (hardware + software, GPU/CPU, memory, OS, library versions) | partial | `docs/ENVIRONMENT.md` + pinned `requirements-lock.txt` (T22). TODO(owner): fill the real cluster hardware/library versions — these are not guessed. |
| Evaluation metrics formally described and motivated | yes | Overall accuracy, mIoU, selective risk/coverage, energy (mJ), MACs; defined in `experiments/*/eval_*` and `experiments/common/energy.py`. |
| Number of algorithm runs per reported result stated | yes | `docs/SEEDS.md` (point-cloud tables: 3 seeds). |
| Analysis beyond single-dimensional summaries (variation/confidence) | yes | Mean±std throughout; CI95 and per-comparison intervals via `significance.csv` (T24). |
| **Significance judged with appropriate statistical tests** | yes | T24 wires Welch t-test + CI95 and a paired sample bootstrap (`--test bootstrap`) into `run_policy_order.py`; the n=3 caveat is printed. |
| All final hyper-parameters listed | partial | Configs under `experiments/*/configs/` list them; paper-scale configs added by T8. |
| Number/range of hyper-parameters tried and selection criterion stated | partial | Ablation sweeps (`configs/ablations/`) document the ranges tried; the selection criterion is the held-out calibration/val split (T10, T15). TODO(owner): consolidate the development-time sweep ranges in `REPRODUCE.md`. |

---

## Summary of open items (honest gaps)

- **Computing infrastructure** (§4): needs the real cluster hardware and pinned
  library versions — `docs/ENVIRONMENT.md` / `requirements-lock.txt` carry
  `TODO(owner)` until supplied (T22).
- **Empirical demonstration of every theoretical claim** (§2): the executable
  checks cover Theorems 2 and 3 and the leak relation; the remaining
  table-level evidence is cluster-run and tracked in `docs/PROVENANCE.md`.
- **Hyper-parameter development ranges** (§4): partially documented; to be
  consolidated in `REPRODUCE.md`.

These are tracked to closure in `IMPLEMENTATION_REPORT.md`.
