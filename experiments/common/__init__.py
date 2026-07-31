"""Shared method modules used by all ASP experiments (implementation-plan T14).

This package holds the single source of truth for the components the paper
describes once but the experiments each need: the calibration certificate
(Theorem 2), and — as later plan tasks land — the LIF neuron, EdgeConv encoder,
selective-scan mixer, Slice-Selection Policy, geometry descriptor, and energy
model. Each experiment folder imports from here so an ablation can be a single
flag that leaves the rest of the pipeline byte-identical (supp. §D.3).
"""
