"""report_energy.py - Regenerate supplementary Table S2 from the shared energy
model (implementation-plan T13).

The per-component FLOP counts default to the paper's Table S2 values
([paper, Table S2]); they are the architecture's analytic FLOPs at the paper
model scale (ModelNet40, D=384, 12 blocks, G=128). Once the paper-scale model
and its selective-scan mixer / EdgeConv encoder are implemented (T6/T7/T8), the
FLOPs can be measured from the model and passed via --flops; until then the
paper values are the documented inputs and are tagged as such.

The energy columns (mJ, share, alpha) are COMPUTED here from those FLOPs, the
firing rate, and T via experiments/common/energy.py - not transcribed. If the
computed values disagree with the paper, they are printed with a clear note
(the plan forbids tuning the code to force agreement).

Usage:
    python report_energy.py --config configs/base/modelnet40_paper.yaml \
        --firing-rate 0.2445 --T 4
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.energy import energy_table

# [paper, Table S2] component FLOPs (G) and type (A=analog/MAC, S=spiking/AC).
PAPER_COMPONENTS = [
    {"name": "Chunk encoder (EdgeConv)", "kind": "A", "gflops": 5.25},
    {"name": "Selective-scan mixer",     "kind": "A", "gflops": 4.54},
    {"name": "Slice-Selection Policy",   "kind": "A", "gflops": 0.28},
    {"name": "LIF head",                 "kind": "S", "gflops": 6.53},
    {"name": "Classifier read-out",      "kind": "A", "gflops": 1.28},
    {"name": "Global context / pos.",    "kind": "A", "gflops": 0.05},
]
# [paper, Table S2] targets for the note-on-discrepancy check.
PAPER_TARGET_MJ = {"Chunk encoder (EdgeConv)": 24.15, "Selective-scan mixer": 20.88,
                   "Slice-Selection Policy": 1.29, "LIF head": 5.75,
                   "Classifier read-out": 5.89, "Global context / pos.": 0.23}
PAPER_TOTAL_MJ = 58.19
PAPER_ANN_MJ = 82.48
PAPER_ALPHA_HEAD = 5.22
PAPER_ALPHA_SYS = 1.42


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="config (informational; FLOPs come from --flops or the "
                         "paper defaults until the paper-scale model exists)")
    ap.add_argument("--firing-rate", type=float, default=0.2445)
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--flops", type=float, nargs=6, default=None,
                    help="override the 6 component FLOPs (G), in table order")
    a = ap.parse_args()

    components = [dict(c) for c in PAPER_COMPONENTS]
    if a.flops is not None:
        for c, g in zip(components, a.flops):
            c["gflops"] = g

    tbl = energy_table(components, a.firing_rate, a.T)

    print("=" * 68)
    print(f"Table S2 (computed)   firing_rate={a.firing_rate}  T={a.T}")
    print("=" * 68)
    print(f"{'Component':<28}{'Type':<6}{'FLOPs(G)':>9}{'mJ':>9}{'Share':>8}")
    print("-" * 68)
    total_g = 0.0
    for r in tbl["rows"]:
        total_g += r["gflops"]
        print(f"{r['name']:<28}{r['kind']:<6}{r['gflops']:>9.2f}"
              f"{r['mj']:>9.2f}{r['share']*100:>7.1f}%")
    print("-" * 68)
    print(f"{'ASP total':<28}{'':<6}{total_g:>9.2f}{tbl['asp_total_mj']:>9.2f}"
          f"{100.0:>7.1f}%")
    print(f"{'ANN-equivalent (all analog)':<34}{total_g:>9.2f}"
          f"{tbl['ann_total_mj']:>9.2f}")
    print(f"alpha_head = {tbl['alpha_head']:.2f}x   "
          f"alpha_sys = {tbl['alpha_sys']:.2f}x")
    print("=" * 68)

    # Discrepancy note (never tune to force agreement).
    diffs = []
    for r in tbl["rows"]:
        tgt = PAPER_TARGET_MJ.get(r["name"])
        if tgt is not None and abs(r["mj"] - tgt) > 0.02:
            diffs.append(f"  {r['name']}: computed {r['mj']:.2f} vs "
                         f"[paper] {tgt:.2f} mJ")
    for label, comp, paper in [("ASP total mJ", tbl["asp_total_mj"], PAPER_TOTAL_MJ),
                               ("ANN mJ", tbl["ann_total_mj"], PAPER_ANN_MJ),
                               ("alpha_head", tbl["alpha_head"], PAPER_ALPHA_HEAD),
                               ("alpha_sys", tbl["alpha_sys"], PAPER_ALPHA_SYS)]:
        if abs(comp - paper) > max(0.02, 0.01 * paper):
            diffs.append(f"  {label}: computed {comp:.2f} vs [paper] {paper:.2f}")
    if diffs:
        print("NOTE: computed values differ from [paper, Table S2] "
              "(reported, not tuned):")
        print("\n".join(diffs))
        print("If the gap is a FLOP-count difference, flag it in PAPER_EDITS.md.")
    else:
        print("Reproduces [paper, Table S2] to the printed precision.")


if __name__ == "__main__":
    main()
