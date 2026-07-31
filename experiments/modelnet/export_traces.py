"""Export Slice-Selection Policy visitation traces (implementation-plan T25).

Supplementary §D.4 promises "objects coloured by visitation rank ... and
per-class visitation statistics" alongside the code, and §J.2 reports concrete
targets (77.3% cross-seed agreement, 6.2% revisit rate, 93.8% coverage). This
script regenerates those artifacts from a trained checkpoint:

  * per-sample ordered visitation lists            -> traces.json
  * per-class slice-visitation frequency           -> visitation_by_class.csv
  * revisit rate / coverage / cross-seed agreement -> trace_summary.json
  * (optional) colour-by-rank point-cloud figures  -> figures/*.png

Provenance is written into every output. Running against the bundled seed-0
diagnostic checkpoints yields diagnostic-provenance traces (a 30-epoch,
small-config sanity run) -- NOT the paper's §J.2 numbers, which come from the
cluster runs. Running with --self-test uses an untrained synthetic model purely
to exercise the code path; such output is labelled untrained and must never be
cited as a result.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from asp.datasets import build_dataset
from asp.eval import collect
from asp.model import ASPConfig, ASPModel


def visitation_lists(selections: np.ndarray) -> list[list[int]]:
    # Per-sample ordered slice indices in the order the policy visited them.
    return [[int(x) for x in row] for row in selections]


def revisit_rate(selections: np.ndarray) -> float:
    # §J.2: fraction of steps that re-select an already-visited slice.
    B, T = selections.shape
    distinct = np.array([len(set(row.tolist())) for row in selections], dtype=float)
    return float(((T - distinct) / T).mean())


def coverage(selections: np.ndarray, n_slices: int) -> float:
    # §J.2: fraction of the available slices the trajectory reaches.
    B, _ = selections.shape
    distinct = np.array([len(set(row.tolist())) for row in selections], dtype=float)
    return float((distinct / n_slices).mean())


def per_class_visitation(selections: np.ndarray, labels: np.ndarray,
                         n_slices: int) -> dict[int, np.ndarray]:
    # For each class: mean count of visits to each slice index across its
    # samples, normalised to a frequency over slice indices.
    out: dict[int, np.ndarray] = {}
    for c in sorted(set(labels.tolist())):
        rows = selections[labels == c]
        counts = np.zeros(n_slices, dtype=float)
        for row in rows:
            for idx in row:
                if 0 <= idx < n_slices:
                    counts[idx] += 1
        total = counts.sum()
        out[int(c)] = counts / total if total > 0 else counts
    return out


def cross_seed_agreement(traces_by_seed: list[np.ndarray]) -> float | None:
    # §J.2 (77.3%): agreement of the FIRST selected slice across seeds, averaged
    # over samples and over all seed pairs. Requires >=2 aligned checkpoints
    # (same test order). Returns None when fewer than two seeds are supplied.
    if len(traces_by_seed) < 2:
        return None
    firsts = [sel[:, 0] for sel in traces_by_seed]
    n = min(len(f) for f in firsts)
    firsts = [f[:n] for f in firsts]
    agreements = []
    for i in range(len(firsts)):
        for j in range(i + 1, len(firsts)):
            agreements.append(float((firsts[i] == firsts[j]).mean()))
    return float(np.mean(agreements))


def load_model(config: dict, ckpt: str | None, device: str) -> ASPModel:
    model = ASPModel(ASPConfig.from_dict(config)).to(device)
    if ckpt is not None:
        state = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)
    return model


def run_one(config: dict, ckpt: str | None, device: str):
    ds = build_dataset(config["dataset"], "test", dict(config))
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, config.get("batch_size", 64), shuffle=False)
    model = load_model(config, ckpt, device)
    raw = collect(model, loader, device)
    sel = raw["selections"].detach().cpu().numpy()
    labels = raw["labels"].detach().cpu().numpy()
    return sel, labels


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", help="base config YAML (dataset + model scale)")
    ap.add_argument("--ckpt", nargs="*", default=None,
                    help="one or more trained checkpoints (>=2 enables "
                         "cross-seed agreement). Omit with --self-test.")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/traces")
    ap.add_argument("--figures", action="store_true",
                    help="render colour-by-rank figures (needs matplotlib)")
    ap.add_argument("--self-test", action="store_true",
                    help="run an untrained synthetic model to exercise the "
                         "pipeline; output is labelled untrained, not a result.")
    a = ap.parse_args()

    if a.self_test:
        config = {"dataset": "synthetic", "k_slices": 16, "batch_size": 32,
                  "num_classes": 8}
        ckpts = [None]
        provenance_note = ("UNTRAINED synthetic self-test -- exercises the trace "
                           "pipeline only; NOT a result, do not cite.")
    else:
        if not a.config:
            ap.error("--config is required unless --self-test is given")
        with open(a.config, encoding="utf-8") as f:
            config = yaml.safe_load(f)
        if not a.ckpt:
            ap.error("--ckpt is required unless --self-test is given. "
                     "TODO(owner): point this at a trained checkpoint; the "
                     "§J.2 targets are 77.3% cross-seed agreement, 6.2% "
                     "revisit, 93.8% coverage [paper, §J.2].")
        ckpts = a.ckpt
        provenance_note = "trace export from supplied checkpoint(s)"

    n_slices = int(config.get("k_slices", 16))
    os.makedirs(a.out, exist_ok=True)

    traces_by_seed = []
    first_sel, first_labels = None, None
    for ci, ckpt in enumerate(ckpts):
        sel, labels = run_one(config, ckpt, a.device)
        traces_by_seed.append(sel)
        if ci == 0:
            first_sel, first_labels = sel, labels

    provenance = {"config": a.config, "checkpoints": ckpts,
                  "dataset": config["dataset"], "n_slices": n_slices,
                  "note": provenance_note}

    with open(os.path.join(a.out, "traces.json"), "w", encoding="utf-8") as f:
        json.dump({"provenance": provenance,
                   "visitation": visitation_lists(first_sel)}, f, indent=2)

    by_class = per_class_visitation(first_sel, first_labels, n_slices)
    with open(os.path.join(a.out, "visitation_by_class.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class"] + [f"slice_{j}" for j in range(n_slices)])
        for c, freq in by_class.items():
            w.writerow([c] + [f"{v:.6f}" for v in freq])

    summary = {"provenance": provenance,
               "revisit_rate": revisit_rate(first_sel),
               "coverage": coverage(first_sel, n_slices),
               "cross_seed_agreement": cross_seed_agreement(traces_by_seed),
               "n_samples": int(first_sel.shape[0])}
    with open(os.path.join(a.out, "trace_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("revisit_rate      =", round(summary["revisit_rate"], 4),
          "[paper, §J.2] target 0.062")
    print("coverage          =", round(summary["coverage"], 4),
          "[paper, §J.2] target 0.938")
    csa = summary["cross_seed_agreement"]
    print("cross_seed_agree  =",
          "N/A (need >=2 seeds)" if csa is None else round(csa, 4),
          "[paper, §J.2] target 0.773")
    print("wrote traces.json, visitation_by_class.csv, trace_summary.json to",
          a.out)

    if a.figures:
        try:
            _render_figures(first_sel, config, a.out)
        except ImportError:
            print("matplotlib not available; skipping --figures")
    return 0


def _render_figures(selections: np.ndarray, config: dict, out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = os.path.join(out, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    n = min(8, selections.shape[0])
    for i in range(n):
        row = selections[i]
        fig, ax = plt.subplots(figsize=(4, 1.2))
        ax.scatter(range(len(row)), [0] * len(row), c=range(len(row)),
                   cmap="viridis")
        for step, sl in enumerate(row):
            ax.annotate(str(int(sl)), (step, 0), ha="center", va="bottom")
        ax.set_yticks([]); ax.set_xlabel("visitation rank")
        ax.set_title(f"sample {i}: slice order")
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"sample_{i}.png"), dpi=90)
        plt.close(fig)
    print("wrote colour-by-rank figures to", fig_dir)


if __name__ == "__main__":
    sys.exit(main())
