"""Shared energy-accounting model (implementation-plan T12/T13).

One source of truth for the paper's efficiency numbers, replacing three
previously inconsistent implementations. Constants are Horowitz (2014), 45 nm:

    E_MAC = 4.6 pJ   E_AC = 0.9 pJ

Binary-input rule (main paper, energy pricing): "A multiply-accumulate collapses
to an accumulate only when the presynaptic activation is binary, which holds at
exactly three sites ... Everything else is priced at E_MAC." So a component is
priced at E_AC (spiking, type 'S') only when its input is a spike train; all
analog (type 'A') components are priced at E_MAC.

A spiking component running T timesteps at mean firing rate r costs
    E = FLOPs * T * r * E_AC,
while its ANN-equivalent single MAC pass costs FLOPs * E_MAC; the ratio is the
per-component acceleration alpha. This reproduces Table S2 exactly (verified:
LIF head 6.53 GFLOP, T=4, r=0.2445 -> 6.53*4*0.2445*0.9 = 5.75 mJ, and
alpha_head = 4.6/(4*0.2445*0.9) = 5.22).
"""

from __future__ import annotations

E_MAC_PJ = 4.6   # Horowitz (2014), 45 nm
E_AC_PJ = 0.9

# Main paper: the three sites where the presynaptic activation is binary, so a
# MAC collapses to an AC. Everything else is priced at E_MAC.
BINARY_INPUT_SITES = ("block_input_projection", "edge_accumulation", "lif_head")


def analog_energy_mj(gflops: float) -> float:
    # GFLOP (1e9) * pJ (1e-12 J) = 1e-3 J = mJ.
    return gflops * E_MAC_PJ


def spiking_energy_mj(gflops: float, firing_rate: float, T: int) -> float:
    # Priced at E_AC because the input is a spike train; scaled by the number of
    # timesteps and the mean firing rate (the fraction of accumulates that fire).
    return gflops * T * firing_rate * E_AC_PJ


def component_energy_mj(gflops: float, kind: str, firing_rate: float = 0.0,
                        T: int = 1) -> float:
    if kind.upper().startswith("S"):
        return spiking_energy_mj(gflops, firing_rate, T)
    return analog_energy_mj(gflops)


def energy_table(components, firing_rate: float, T: int) -> dict:
    # components: list of {name, kind ('A'/'S'), gflops}. Returns the Table S2
    # rows (with mJ and share), ASP total, ANN-equivalent, and the alphas.
    rows = []
    asp_total = 0.0
    ann_total = 0.0
    for c in components:
        mj = component_energy_mj(c["gflops"], c["kind"], firing_rate, T)
        ann_mj = analog_energy_mj(c["gflops"])   # ANN prices everything at MAC
        rows.append({"name": c["name"], "kind": c["kind"],
                     "gflops": c["gflops"], "mj": mj, "ann_mj": ann_mj})
        asp_total += mj
        ann_total += ann_mj
    for r in rows:
        r["share"] = r["mj"] / asp_total if asp_total else 0.0
    lif = next((r for r in rows if r["kind"].upper().startswith("S")), None)
    alpha_head = (lif["ann_mj"] / lif["mj"]) if lif and lif["mj"] else float("nan")
    alpha_sys = ann_total / asp_total if asp_total else float("nan")
    return {"rows": rows, "asp_total_mj": asp_total, "ann_total_mj": ann_total,
            "alpha_sys": alpha_sys, "alpha_head": alpha_head,
            "firing_rate": firing_rate, "T": T}


def phase_boundary(a: float, lam: float, kappa: float,
                   lam0: float = 0.9, r: float = 2.0) -> float:
    # Prop. S25 phase boundary phi* = (lam0 + a) / ((r + lam) + kappa * a).
    # a = analog cost, lam = leak/firing term, kappa = prefix-recompute factor,
    # lam0 = initial leak (0.9). See report_phase_boundary.py; parameter
    # provenance is documented there and in docs/PROVENANCE.md.
    return (lam0 + a) / ((r + lam) + kappa * a)
