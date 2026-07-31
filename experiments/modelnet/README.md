# ModelNet10 and ModelNet40

This folder contains the point-cloud classification workflow used for the
ModelNet experiments, along with source-level ablations and verification
utilities.

## Layout

- `asp/` — model, spiking selective policy, geometry, training, and metrics.
- `configs/base/` — base configurations for ModelNet10, ModelNet40, and a
  small synthetic sanity-check dataset.
- `configs/ablations/` — A1–A5 ablation overrides.
- `configs/strengthening/` — additional point-cloud stress-test overrides.
- `experiments/run.py` — combined training/evaluation runner.

## Data layout

Set `data_root` in the base configuration (or edit the YAML file).  The loader
expects the standard `modelnet40_normal_resampled` extraction:

```text
data_root/
  modelnet40_normal_resampled/
    modelnet10_shape_names.txt
    modelnet40_shape_names.txt
    modelnet10_train.txt
    modelnet10_test.txt
    modelnet40_train.txt
    modelnet40_test.txt
    class_name/*.txt
```

Each shape file must contain comma-separated point rows.  The loader reads the
first three coordinates and resamples them to `n_points`.

## Run order

From this directory:

```bash
python tests/test_suite.py
```

Run a short synthetic smoke experiment before a dataset-backed run:

```bash
python -m experiments.run \
  --base configs/base/synthetic.yaml \
  --exp configs/ablations/A1_theta.yaml \
  --seeds 0 --epochs 1
```

Train a ModelNet40 configuration:

```bash
python -m experiments.run \
  --base configs/base/modelnet40.yaml \
  --exp configs/ablations/A1_theta.yaml \
  --seeds 0
```

Use `configs/base/modelnet10.yaml` for ModelNet10.  Output files are written
under `results/`, which is ignored by Git.

## Policy visitation traces

`export_traces.py` regenerates the visitation artifacts promised in
supplementary §D.4 from a trained checkpoint: per-sample ordered visitation
lists (`traces.json`), per-class slice-visitation frequency
(`visitation_by_class.csv`), and a summary (`trace_summary.json`) with revisit
rate, coverage, and cross-seed agreement. Optional colour-by-rank figures need
`matplotlib` and `--figures`.

```bash
python export_traces.py --config configs/base/modelnet40.yaml \
  --ckpt path/to/seed0.pt path/to/seed1.pt path/to/seed2.pt
```

The §J.2 targets these traces should reproduce are **77.3% cross-seed
agreement, 6.2% revisit rate, and 93.8% coverage** [paper, §J.2]. Those numbers
come from the cluster runs; supply the corresponding checkpoints to measure
them here. TODO(owner): point `--ckpt` at the trained ModelNet40 seed
checkpoints (see `docs/PROVENANCE.md`) and record the `[measured]` output. A
`--self-test` mode runs an untrained synthetic model to exercise the pipeline;
its output is labelled untrained and is not a result.

## Evaluation

`experiments/run.py` evaluates after the configured interval and writes a JSON
summary per seed.  `experiments/aggregate.py` can combine those summaries once
all intended seeds have completed.

See `../../docs/PAPER_CODE_CROSSCHECK.md` before treating a default
configuration as an exact reproduction of manuscript results.

## Bundled source diagnostics

The available seed-0 diagnostic outputs are stored outside this experiment
folder:

- Results: `../../artifacts/source_diagnostics/results/`
- Weights: `../../artifacts/source_diagnostics/weights/`
- Exact diagnostic base configs:
  `../../artifacts/source_diagnostics/configs/`

These are 30-epoch diagnostic runs and are not manuscript checkpoints. Validate
all 50 state dictionaries against this implementation from the repository root:

```bash
python tools/validate_diagnostic_weights.py
```
