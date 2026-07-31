# Cluster Retrieval Checklist

Most of the paper's runs were executed on external university H100/H200
clusters and their outputs are **not yet in this repository**. Under the AAAI-27
rule that materials must be provided at submission time (not "released after
acceptance"), those outputs only count as reproducibility evidence once they are
in the submission. This checklist is the highest-leverage task in the plan: it
converts already-completed cluster work into reviewer-visible evidence.

Work through it on the cluster. **Logs and JSON/CSV summaries are almost free —
pull all of them.** Checkpoints are the expensive part; prioritise by the
Priority column.

## What to pull

| Paper artifact | Pull from cluster | Approx. size | Priority |
|---|---|---|---|
| Table 1 (MN10 / MN40) | training log, final `summary.json`, config actually used, per-seed test accuracy | KB | **P0** |
| Table 2 / S10 / S11 (M=16) | `rows.csv`, `table_s4.txt`, `significance.csv`, per-seed anytime curves, the three seed checkpoints | MB–GB | **P0** |
| Table S12 (§J.1) | calibration split indices, per-sample stopped margins + correctness, the `n=1,232` manifest | KB | **P0** |
| Table S2 / Fig. 2 | per-layer measured firing rates, FLOP counts per component | KB | **P0** |
| §J.3 (`W_u=0`), §J.4 (fixed order) | logs + per-seed accuracies | KB | P1 |
| Table 3 / S8 / S9 (S3DIS A0–A3) | four training logs, `s3dis_best.pt` for A3, per-class IoU dumps | GB | P1 |
| Tables S4–S7 (foveated) | control + foveated + GRU checkpoints, MAC-hook output, exit histograms | GB | P1 |
| §J.5–J.9 | robustness tables, exit-time histogram, calibration at exit, wall-clock trace | KB | P2 |
| §D.1b / Table S3 | the 8-class synthetic audit run outputs | MB | P2 |

Rank by size: **all logs and JSON/CSV summaries should come across** (cheap).
For checkpoints, prioritise the M=16 seeds (Table 2 is the headline mechanism
evidence) and the foveated dense control (the only capacity-controlled test).

## Where to put what you retrieve

Land each run under `artifacts/cluster_runs/<experiment>/<table_or_section>/`
with this layout (see `artifacts/cluster_runs/README.md`):

```
artifacts/cluster_runs/<experiment>/<table_or_section>/
├── config.yaml          # the config ACTUALLY used, verbatim
├── log.txt              # raw training/eval log
├── summary.json         # metrics as emitted
├── rows.csv             # per-seed rows where applicable
├── README.md            # what this run is, its recipe, what it does/does not license
└── PROVENANCE.txt       # cluster, GPU, date, git SHA, command line
```

`tools/validate_repository.py` enforces that **every** directory under
`artifacts/cluster_runs/` contains a `PROVENANCE.txt`, so a landed run cannot
be ambiguous about where it came from.

## For each retrieved run, record in PROVENANCE.txt

- Cluster name / partition and GPU model (e.g. "H100 80GB", "H200 141GB")
- Date of the run and the git SHA of the code that produced it
- The exact command line invoked
- Wall-clock time and peak GPU memory (feeds `docs/ENVIRONMENT.md`)
- Library versions if they differ from `requirements-lock.txt`

## After retrieval

1. Fill the matching rows of `docs/PROVENANCE.md` (change `TODO(owner)` /
   "not shipped" cells to the shipped path).
2. Fill `docs/ENVIRONMENT.md` and `requirements-lock.txt` from the recorded
   hardware/versions (closes T22).
3. Fill the "Verified here" column of `REPRODUCE.md` with `[measured]` values
   where a run reproduced a table.
4. Re-run `python tools/validate_repository.py`.

Where a run genuinely cannot be retrieved before the deadline, leave the
`docs/PROVENANCE.md` cell as `TODO(owner)` with the exact regenerating command —
an accurate, incomplete manifest reads far better than silence.
