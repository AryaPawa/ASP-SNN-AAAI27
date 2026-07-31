"""report_phase_boundary.py - Regenerate Figure S7's phase-boundary curve
(implementation-plan T13).

Prop. S25 gives the phase boundary phi* = (lam0 + a) / ((r + lam) + kappa * a).
This script sweeps the prefix-recompute factor kappa and plots phi*, then marks
the measured operating point (a=9.12, lam=0.2445, phi=0.96, kappa=2.5), at which
phi* ~= 0.40. Parameter provenance is [paper]; the values are documented inputs,
and the curve is computed, not transcribed.

Outputs a PNG to results/ (git-ignored). Prints phi* at the operating point.

Usage:
    python report_phase_boundary.py
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.energy import phase_boundary

# [paper] measured operating point.
OP_A = 9.12
OP_LAM = 0.2445
OP_KAPPA = 2.5
OP_PHI = 0.96
LAM0 = 0.9
R = 2.0


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()

    phi_star_op = phase_boundary(OP_A, OP_LAM, OP_KAPPA, LAM0, R)
    print(f"phi* at operating point (a={OP_A}, lam={OP_LAM}, kappa={OP_KAPPA}) "
          f"= {phi_star_op:.4f}   [paper target ~= 0.40]")
    print(f"measured operating firing rate phi = {OP_PHI} > phi*  "
          f"-> {'spiking regime favoured' if OP_PHI > phi_star_op else 'analog regime'}")

    if a.no_plot:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib/numpy not available; skipping plot")
        return

    os.makedirs(a.out, exist_ok=True)
    kappas = np.linspace(1.0, 4.0, 100)
    phis = [phase_boundary(OP_A, OP_LAM, float(k), LAM0, R) for k in kappas]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(kappas, phis, color="#4C72B0", lw=2, label="phi* (Prop. S25)")
    ax.scatter([OP_KAPPA], [phi_star_op], color="#DC143C", zorder=5,
               label=f"operating point (kappa={OP_KAPPA}, phi*={phi_star_op:.2f})")
    ax.axhline(OP_PHI, ls="--", color="gray", alpha=0.7,
               label=f"measured phi={OP_PHI}")
    ax.set_xlabel("prefix-recompute factor kappa")
    ax.set_ylabel("phase boundary phi*")
    ax.set_title("Figure S7: energy phase boundary [paper params]")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(a.out, "phase_boundary.png")
    fig.savefig(path, dpi=200)
    print("wrote", os.path.abspath(path))


if __name__ == "__main__":
    main()
