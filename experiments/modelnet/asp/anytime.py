from __future__ import annotations

import torch

from . import metrics as M


def anytime_curve(logits: torch.Tensor, labels: torch.Tensor,
                  ks=None, readout: str = "mean_prefix") -> dict:

    B, K, C = logits.shape
    ks = list(ks) if ks is not None else list(range(1, K + 1))
    out = {}
    for k in ks:
        # T11: readout at budget k averages logits up to k (paper default),
        # or reads the single k-th step under the legacy "last" readout.
        preds = M.prefix_readout(logits, int(k), readout).argmax(-1)
        out[k] = (preds == labels).float().mean().item()
    return out


def budget_exit_stats(logits: torch.Tensor, margins: torch.Tensor,
                      labels: torch.Tensor, theta: float,
                      readout: str = "mean_prefix") -> dict:

    es = M.exits_from_margins(margins, theta)
    preds = M.exit_predictions(logits, es, readout)
    acc = (preds == labels).float().mean().item()
    return {"theta": theta, "tau_bar": es.float().mean().item(),
            "acc_theta": acc, "exit_rate": (es < margins.shape[1]).float().mean().item()}


def summarize_rule(raw: dict, thetas, ks=None, readout: str = "mean_prefix") -> dict:
    logits, margins, labels = raw["logits"], raw["margins"], raw["labels"]
    return {
        "readout": readout,
        "acc_full_K": (logits[:, -1].argmax(-1) == labels).float().mean().item(),
        "anytime": anytime_curve(logits, labels, ks, readout),
        "theta_rows": [budget_exit_stats(logits, margins, labels, t, readout)
                       for t in thetas],
    }
