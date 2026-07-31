"""Unit tests for the shared energy model (T12/T13).

Locks in the Table S2 reproduction: the paper's component FLOPs + firing rate
0.2445 + T=4 must yield the paper's mJ, total, ANN-equivalent, and alphas.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from energy import energy_table, phase_boundary, E_MAC_PJ, E_AC_PJ

PAPER_COMPONENTS = [
    {"name": "Chunk encoder (EdgeConv)", "kind": "A", "gflops": 5.25},
    {"name": "Selective-scan mixer",     "kind": "A", "gflops": 4.54},
    {"name": "Slice-Selection Policy",   "kind": "A", "gflops": 0.28},
    {"name": "LIF head",                 "kind": "S", "gflops": 6.53},
    {"name": "Classifier read-out",      "kind": "A", "gflops": 1.28},
    {"name": "Global context / pos.",    "kind": "A", "gflops": 0.05},
]


def test_constants():
    assert E_MAC_PJ == 4.6 and E_AC_PJ == 0.9
    print("[ok] Horowitz constants E_MAC=4.6 pJ, E_AC=0.9 pJ")


def test_table_s2_reproduction():
    t = energy_table(PAPER_COMPONENTS, firing_rate=0.2445, T=4)
    by = {r["name"]: r["mj"] for r in t["rows"]}
    assert abs(by["Chunk encoder (EdgeConv)"] - 24.15) < 0.02
    assert abs(by["Selective-scan mixer"] - 20.88) < 0.02
    assert abs(by["Slice-Selection Policy"] - 1.29) < 0.02
    assert abs(by["LIF head"] - 5.75) < 0.02
    assert abs(by["Classifier read-out"] - 5.89) < 0.02
    assert abs(t["asp_total_mj"] - 58.19) < 0.05
    assert abs(t["ann_total_mj"] - 82.48) < 0.05
    assert abs(t["alpha_sys"] - 1.42) < 0.01
    assert abs(t["alpha_head"] - 5.22) < 0.02
    print(f"[ok] Table S2 reproduced: total={t['asp_total_mj']:.2f} mJ, "
          f"alpha_sys={t['alpha_sys']:.2f}, alpha_head={t['alpha_head']:.2f}")


def test_binary_input_rule():
    # An analog LIF head (priced at E_MAC) must cost more than the spiking one.
    spiking = energy_table(PAPER_COMPONENTS, 0.2445, 4)
    analog = energy_table([{**c, "kind": "A"} for c in PAPER_COMPONENTS], 0.2445, 4)
    assert analog["asp_total_mj"] > spiking["asp_total_mj"]
    print("[ok] spiking LIF head cheaper than analog (binary-input rule)")


def test_phase_boundary_operating_point():
    phi = phase_boundary(a=9.12, lam=0.2445, kappa=2.5)
    assert abs(phi - 0.40) < 0.01, phi
    print(f"[ok] phase boundary phi*={phi:.4f} ~= 0.40 at kappa=2.5")


if __name__ == "__main__":
    test_constants()
    test_table_s2_reproduction()
    test_binary_input_rule()
    test_phase_boundary_operating_point()
    print("\nALL ENERGY TESTS PASS")
