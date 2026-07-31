"""Unit tests for the split-conformal calibration certificate (T9).

Two acceptance checks from the plan:
  1. bentkus_ucb brackets a known Bernoulli rate at the nominal 1-delta
     frequency over many resamples.
  2. calibrate_theta on a well-calibrated synthetic classifier returns a
     theta_hat whose empirical selective risk is at or below alpha_star.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from calibration import (bentkus_ucb, calibrate_theta, check_risk_monotone,
                         selective_risk_table)


def test_bentkus_coverage():
    rng = np.random.default_rng(0)
    p_true, n, delta, trials = 0.10, 200, 0.05, 2000
    covered = 0
    for _ in range(trials):
        k = int(rng.binomial(n, p_true))
        ucb = bentkus_ucb(k, n, delta)
        covered += ucb >= p_true
    frac = covered / trials
    assert frac >= 1.0 - delta, f"coverage {frac:.3f} < {1 - delta}"
    print(f"[ok] bentkus_ucb coverage {frac:.3f} >= {1 - delta}")


def test_bentkus_monotone_in_k():
    # More observed errors -> a wider (larger) upper bound.
    n, delta = 300, 0.05
    prev = -1.0
    for k in range(0, 60, 5):
        ucb = bentkus_ucb(k, n, delta)
        assert ucb >= prev - 1e-12, f"ucb not monotone at k={k}"
        prev = ucb
    print("[ok] bentkus_ucb is non-decreasing in the error count")


def test_calibrate_on_wellcalibrated():
    rng = np.random.default_rng(1)
    n = 4000
    conf = rng.uniform(0.0, 1.0, size=n)          # per-sample confidence
    correct = (rng.uniform(0.0, 1.0, size=n) < conf).astype(float)
    margins = conf.reshape(-1, 1)                  # T=1 stopped score
    correct = correct.reshape(-1, 1)
    out = calibrate_theta(margins, correct, alpha_star=0.05, delta=0.05,
                          theta_grid=np.linspace(0.0, 0.99, 100))
    assert out["theta_hat"] is not None, "no theta met the risk target"
    # Empirical selective risk at theta_hat must be <= alpha_star (it is
    # bounded above by the certified UCB, which is <= alpha_star by selection).
    row = next(r for r in out["table"] if r["theta"] == out["theta_hat"])
    assert row["empirical_selective_risk"] <= 0.05 + 1e-9, row
    assert row["certified_ucb"] <= 0.05 + 1e-9, row
    print(f"[ok] calibrate_theta: theta_hat={out['theta_hat']:.3f} "
          f"emp_risk={row['empirical_selective_risk']:.4f} "
          f"ucb={row['certified_ucb']:.4f} coverage={row['coverage']:.3f}")


def test_risk_monotone_flag():
    rng = np.random.default_rng(2)
    n = 3000
    conf = rng.uniform(0.0, 1.0, size=n).reshape(-1, 1)
    correct = (rng.uniform(0.0, 1.0, size=n).reshape(-1, 1) < conf).astype(float)
    table = selective_risk_table(conf, correct, np.linspace(0.0, 0.95, 40))
    ok, offending = check_risk_monotone(table)
    # A well-calibrated classifier has selective risk non-increasing in theta.
    assert ok, f"unexpected non-monotonicity: {offending[:3]}"
    print("[ok] selective risk is non-increasing in theta (monotone check)")


def test_edge_cases():
    assert bentkus_ucb(0, 0, 0.05) == 1.0          # no exits -> worst case
    assert bentkus_ucb(10, 10, 0.05) == 1.0        # all errors -> 1.0
    assert 0.0 <= bentkus_ucb(0, 100, 0.05) <= 1.0
    print("[ok] edge cases (n=0, all-errors, zero-errors)")


if __name__ == "__main__":
    test_bentkus_coverage()
    test_bentkus_monotone_in_k()
    test_calibrate_on_wellcalibrated()
    test_risk_monotone_flag()
    test_edge_cases()
    print("\nALL CALIBRATION TESTS PASS")
