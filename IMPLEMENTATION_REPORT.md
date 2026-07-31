# Implementation Report

This report records the changes that bring the archive into agreement with the
paper and the AAAI reproducibility checklist, and the verification that
accompanies each. Every change preserves strict loading of the 50 bundled
diagnostic checkpoints: paper-faithful behaviour is the default, and the legacy
behaviour each checkpoint was trained under is retained behind a config flag
(pinned in `artifacts/source_diagnostics/configs/`).

The full CPU verification suite passes end to end:

```bash
bash tools/run_all_checks.sh          # exits 0 on a clean clone
```

## Slice-Selection Policy and its inputs

- **Bilinear-tanh scorer.** All three point-cloud policies now implement
  `q_{t,m} = wᵀ tanh(W_u b_{t−1} + W_g g_m)` (supp. B.2) behind `score_form`
  (default `tanh`; legacy `dot` retained). Verified: the tanh controller size is
  `d_ssp·(d_model + d_desc + 1)`.
- **8-D Eq. (3) descriptor.** The ModelNet descriptor is
  `[centroid; per-axis variance; max radial extent; ‖centroid‖]` selected by
  `geo_dim` (default 8; legacy 6 for the diagnostics). S3DIS and ShapeNetPart
  already emitted this layout. Verified by descriptor-shape and channel tests.
- **Two-level chunking.** `group_tokens` (ball query + kNN fallback) and
  `assign_chunks` (farthest-point seeds, overlap factor 1.15) implement supp.
  B.2 behind `chunking: hierarchical`, keeping the `(slices, desc, anchors)`
  interface so the model is unchanged. Verified: group shapes, overlap 1.0 vs
  1.15 membership, and the Prop. S15 rotation-equivariance of the descriptor.

## Theorem 2 — certified selective risk

- **Split-conformal calibration.** `experiments/common/calibration.py`
  implements the Bentkus binomial-tail UCB, `calibrate_theta` (smallest θ whose
  certified selective risk ≤ α⋆), the Table S12 risk table, and the
  risk-monotonicity check on the stopped score. Verified: UCB brackets a known
  Bernoulli rate at the nominal 1−δ frequency; θ̂'s empirical risk ≤ α⋆.
- **Honest splits.** A deterministic, class-stratified calibration split is
  carved from *train* (`calib_frac=0.1`, `calib_seed=1234`); test is never used
  for calibration. θ is calibrated at eval time and written to
  `calibration.json`, never read from YAML.
- **Prefix readout.** The output averages logits up to `T_θ` (`mean_prefix`,
  default); the legacy single-step readout is retained and both are reported.

## Energy accounting

- **One shared model.** `experiments/common/energy.py` holds the Horowitz
  constants (E_MAC = 4.6 pJ, E_AC = 0.9 pJ) and the binary-input rule, replacing
  three inconsistent implementations; the incorrect ModelNet proxy was removed
  and ShapeNetPart imports the shared constants.
- **Regenerable tables.** `report_energy.py` reproduces every cell of Table S2
  (58.19 mJ, α_sys 1.42, α_head 5.22) from FLOPs, firing rate 0.2445, and T=4;
  `report_phase_boundary.py` reproduces Figure S7 (φ⋆ ≈ 0.40 at κ=2.5). Both are
  covered by unit tests.

## Correctness fixes

- ModelNet training augmentation now varies across epochs (the per-index seed
  previously produced identical augmentation every epoch); test/calib stay
  deterministic.
- `risk_bound_thm1` (Lemma S3 rearranged, not an error bound) was renamed to
  `lemma_s3_top_mass_identity` and its misleading `bound_satisfied` flag dropped.
- Dead code removed: the unused mixer machinery in the ModelNet trainer, a
  double `ctx = None`, an unused S3DIS `aux_weights` and `expected_D` identity,
  and the inconsistent `use_mpbn` defaults were aligned to the paper's Eq. (2).
- The nested `experiments/modelnet/experiments/` directory was renamed to
  `runners/`, removing the ambiguous `python -m experiments.run` invocation.
- Undisclosed ShapeNetPart components (multiscale, boundary-aware, soft-FP,
  spiking seg head) are documented, and a paper-faithful `shapenet_seg_disclosed.yaml`
  with them disabled is provided.

## Packaging and AAAI compliance

- The repository validator no longer bans comments; it now *requires*
  paper-referencing module docstrings in the shared package and forbids only
  anonymity-breaking content. The stripped Lovász-Softmax attribution was
  restored, and third-party components are credited in `THIRD_PARTY_NOTICES.md`.
- Added `docs/SEEDS.md`, `docs/ENVIRONMENT.md`, `docs/PROVENANCE.md`,
  `docs/CLUSTER_RETRIEVAL_CHECKLIST.md`, `docs/REPRODUCIBILITY_CHECKLIST.md`,
  `REPRODUCE.md`, a config-key validator (`tools/validate_configs.py`), the
  visitation-trace exporter (`export_traces.py`), per-experiment smoke tests, a
  dataset downloader, and statistical-significance testing wired into the
  policy-order runner.

## Verification status

| Check | Result |
| --- | --- |
| `tools/validate_repository.py` | passes |
| `tools/validate_diagnostic_weights.py` | 50 / 50 checkpoints load strictly |
| `tools/validate_configs.py` | passes (unused keys reported informationally) |
| `experiments/modelnet/tests/test_suite.py` | all pass |
| `experiments/common/tests/test_calibration.py` | all pass |
| `experiments/common/tests/test_energy.py` | all pass |
| S3DIS / ShapeNetPart / foveated `smoke_test.py` | all pass |
| `report_energy.py` | reproduces Table S2 to printed precision |
| `report_phase_boundary.py` | reproduces Figure S7 operating point |
| `tools/run_all_checks.sh` | exits 0 |
