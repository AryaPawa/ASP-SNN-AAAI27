# Seeds and Randomness

This document answers the AAAI reproducibility checklist item:

> *If an algorithm depends on randomness, then the method used for setting seeds
> is described in a way sufficient to allow replication.*

It states which seeds each reported table uses, where every seed is set in code,
and — honestly — where the runs are **not** bitwise deterministic and why.

## Seeds per reported artifact

| Paper artifact | Seeds | Set where |
|---|---|---|
| Table 1 (ModelNet10 / ModelNet40) | 0, 1, 2 | `experiments/modelnet/runners/run_policy_order.py` (`--seeds`, default `[0,1,2]`) |
| Table 2 / S10 / S11 (policy order, M=4 / M=16) | 0, 1, 2 | same |
| §J.3 (`W_u=0`) / §J.4 (fixed order) ablations | 0, 1, 2 | same, with a `--set policy=...` override |
| S3DIS (Table 3 / S8 / S9) | `cfg.seed` (default 42) | `experiments/s3dis/config.py::set_seed` |
| ShapeNetPart | `cfg.seed` (default 42) | `experiments/shapenetpart/config.py::set_seed` |
| Foveated ImageNet-100 (Tables S4–S7) | `cfg.seed` (default 42) | `experiments/foveated_imagenet100/config.py::set_seed` |

Three seeds per point-cloud table is the reported protocol. With `n=3`, a
standard-deviation estimate carries roughly 40% relative error; the paper's
supplementary §I already states this, and the significance tests wired in by T24
report the caveat alongside every comparison.

## Where each seed is set

- **ModelNet classifier / policy runs.** `runners/run.py` and
  `runners/run_policy_order.py` call `torch.manual_seed(seed)` at the start of
  each seed's run, iterating the seed list.
- **S3DIS / ShapeNetPart / Foveated.** Each experiment's `config.py::set_seed`
  seeds `random`, `numpy`, `torch`, and `torch.cuda` (`manual_seed_all`), and is
  invoked from the training and evaluation entry points (`train_*`, `eval_*`).
- **Dataset augmentation generators.** The point-cloud loaders use a
  per-sample `torch.Generator` (e.g. `modelnet.py`, `synthetic.py`). The
  *deterministic* generators are appropriate for `test`/`calib` splits; the
  training-time determinism bug (identical augmentation every epoch) is fixed by
  T28 so that training augmentation varies across epochs while `test`/`calib`
  stay reproducible.
- **Calibration split (Theorem 2 / T10).** The held-out calibration split is
  carved deterministically from the training partition with a fixed
  `calib_seed` (default `1234`), independent of the model seed, so the conformal
  guarantee rests on a fixed, reproducible split. This is added in Phase C (T10);
  once present, `n_cal` and the split seed are written into every
  `calibration.json`.

## Determinism caveat (stated, not hidden)

`config.py::set_seed` in the S3DIS, ShapeNetPart, and Foveated experiments sets:

```python
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = True
# and, when available:
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
```

`cudnn.benchmark=True` lets cuDNN pick algorithms by autotuning, and TF32
matmuls trade a few mantissa bits for throughput. Both mean that **runs are
reproducible up to seed-level statistical variation, not bit-for-bit identical**,
even on the same hardware. This is a deliberate throughput choice; we report it
rather than claim exact determinism. A reviewer wanting stricter determinism can
set `cudnn.deterministic = True`, `cudnn.benchmark = False`, and disable TF32,
at a throughput cost and without changing the reported conclusions.

The one place bitwise equality *is* asserted is `verify_streaming.py` (T7),
which runs the selective-scan prefix/stream equivalence in float64 on CPU and
checks an exact zero difference — that is a numerical-identity proof, not a
training run, and does not depend on cuDNN autotuning.
