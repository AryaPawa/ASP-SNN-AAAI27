# Cluster Runs

This directory is the landing area for artifacts retrieved from the external
H100/H200 clusters where the paper's runs were executed. It is currently a
scaffold: as runs are retrieved (see `docs/CLUSTER_RETRIEVAL_CHECKLIST.md`),
each lands in its own subdirectory.

Layout for each landed run:

```
<experiment>/<table_or_section>/
├── config.yaml          # the config ACTUALLY used, verbatim
├── log.txt              # raw training/eval log
├── summary.json         # metrics as emitted (only what the run emitted)
├── rows.csv             # per-seed rows where applicable
├── README.md            # what this run is and what it does/does not license
└── PROVENANCE.txt       # cluster, GPU, date, git SHA, command line
```

Discipline (mirroring `artifacts/source_diagnostics/`):

- **Only real emitted output goes here.** These files must contain what a run
  actually produced. Never transcribe a `[paper]` value into a `summary.json`
  or `rows.csv` in this tree — that would present a cluster number as locally
  generated output. `[paper]` targets belong in `docs/`, `REPRODUCE.md`, and
  `docs/PROVENANCE.md`, clearly tagged.
- **Every subdirectory must contain a `PROVENANCE.txt`.**
  `tools/validate_repository.py` enforces this so no landed run is ambiguous
  about its origin.
- Each run's `README.md` states the recipe it used and what it does and does
  not license a reader to conclude.

Until runs are retrieved, `docs/PROVENANCE.md` records, for every paper table
and figure, whether it is shipped here and how to regenerate it.
