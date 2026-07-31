"""Wiring for split-conformal calibration (implementation-plan T9).

Collects the per-step margins and per-step correctness on the held-out
CALIBRATION split, then certifies the exit threshold theta with
experiments/common/calibration.py (Theorem 2 / S4). The stopped score is handled
inside calibrate_theta: for each candidate theta it recomputes the stopping time
tau_theta and evaluates the readout prediction at that step, i.e. it calibrates
on S^theta(X) = Delta_{tau_theta(X)}(X), not the final-step margin.

theta is therefore never read from YAML at eval time; it is measured on unseen,
exchangeable data that never touches the reported test metric.
"""

from __future__ import annotations

import json
import os
import sys

import torch
from torch.utils.data import DataLoader

from .datasets import build_dataset
from .eval import collect
from .metrics import prefix_readout


def _load_calibrate_theta():
    # experiments/common is a sibling of the modelnet folder; add the top-level
    # experiments/ dir so `common` is importable while each folder still runs
    # standalone from its own directory.
    here = os.path.dirname(os.path.abspath(__file__))          # .../modelnet/asp
    experiments_dir = os.path.dirname(os.path.dirname(here))   # .../experiments
    if experiments_dir not in sys.path:
        sys.path.insert(0, experiments_dir)
    from common.calibration import calibrate_theta
    return calibrate_theta


def build_calib_loader(cfg: dict):
    # The only sanctioned source of calibration data: the "calib" split, which
    # build_dataset guarantees is carved from TRAIN, never from test.
    calib_frac = float(cfg.get("calib_frac", 0.1))
    if calib_frac <= 0.0:
        return None
    ds = build_dataset(cfg["dataset"], "calib", dict(cfg))
    if len(ds) == 0:
        return None
    return DataLoader(ds, cfg.get("batch_size", 64), shuffle=False,
                      num_workers=cfg.get("num_workers", 0))


def _per_step_correct(raw: dict, readout: str):
    logits, labels = raw["logits"], raw["labels"]
    T = logits.shape[1]
    cols = [(prefix_readout(logits, t, readout).argmax(-1) == labels).float()
            for t in range(1, T + 1)]
    return torch.stack(cols, 1).cpu().numpy()


@torch.no_grad()
def calibrate_theta_on_calib(model, calib_loader, device, cfg, out_dir=None,
                             filename="calibration.json"):
    # Returns (theta_hat, payload). Writes calibration.json when out_dir is set.
    if calib_loader is None:
        return None, {"theta_hat": None, "n_cal": 0,
                      "note": "no calibration split (calib_frac<=0)"}
    calibrate_theta = _load_calibrate_theta()
    readout = cfg.get("exit_readout", "mean_prefix")
    alpha = float(cfg.get("alpha_star", 0.05))
    delta = float(cfg.get("delta", 0.05))
    grid = cfg.get("theta_grid")
    raw = collect(model, calib_loader, device)  # theta=2.0 -> full trajectories
    margins = raw["margins"].cpu().numpy()
    correct = _per_step_correct(raw, readout)
    res = calibrate_theta(margins, correct, alpha, delta, grid)
    payload = {"alpha_star": alpha, "delta": delta,
               "n_cal": int(margins.shape[0]),
               "theta_hat": res["theta_hat"],
               "monotone_ok": res["monotone_ok"],
               "offending_pairs": res["offending_pairs"],
               "readout": readout,
               "table": res["table"]}
    if out_dir is not None:
        with open(os.path.join(out_dir, filename), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    return res["theta_hat"], payload
