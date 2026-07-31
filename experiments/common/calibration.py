"""Split-conformal selective-risk calibration (main-paper Theorem 2 / supp. S4).

The paper certifies the exit threshold theta rather than tuning it: given a
held-out calibration split, it picks

    theta_hat = min{ theta : UCB_delta( Rhat_n(theta), n * phi_hat_n(theta) )
                              <= alpha_star }

where UCB_delta is the binomial-tail (Bentkus 2004) upper confidence bound on the
selective risk, Rhat_n is the empirical selective risk (error rate among samples
that exited under theta), and phi_hat_n is the coverage (fraction that exited).

Crucially (supp. Theorem S19), the score is the margin AT THE STOPPING TIME,
S^theta(X) = Delta_{tau_theta(X)}(X), not the final-step margin: for each theta
the stopping time is recomputed and the certificate is evaluated on the stopped
prediction. This module implements the certificate and the monotonicity check
the main paper says it verifies on the calibration split rather than assumes.

Bentkus reference: V. Bentkus, "On Hoeffding's inequalities", Ann. Probab. 2004.
"""

from __future__ import annotations

import math

import numpy as np

try:
    from scipy.special import betainc as _betainc
except ImportError:  # pragma: no cover - scipy is a declared dependency
    _betainc = None

# Bentkus' inequality carries the constant e; the certified tail target is
# delta / e (see Bentkus 2004, and its use in Learn-then-Test style bounds).
BENTKUS_CONSTANT = math.e


def _binom_cdf(k: int, n: int, p: float) -> float:
    # P(Bin(n, p) <= k) via the regularised incomplete beta function:
    #   F(k; n, p) = I_{1-p}(n-k, k+1).
    if k >= n:
        return 1.0
    if k < 0:
        return 0.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    if _betainc is None:  # pragma: no cover
        raise RuntimeError("scipy is required for the Bentkus UCB")
    return float(_betainc(n - k, k + 1, 1.0 - p))


def bentkus_ucb(k_errors: int, n_exited: int, delta: float) -> float:
    # (1 - delta) upper confidence bound on a Bernoulli rate from the binomial
    # tail. Solve  min{ p : P(Bin(n_exited, p) <= k_errors) <= delta / e }
    # by bisection; the CDF is monotone decreasing in p, so the set is [p*, 1]
    # and its minimum p* is the bound.
    n = int(n_exited)
    k = int(k_errors)
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    target = delta / BENTKUS_CONSTANT
    lo, hi = 0.0, 1.0  # cdf(lo)=1 > target ; cdf(hi)=0 <= target
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _binom_cdf(k, n, mid) <= target:
            hi = mid
        else:
            lo = mid
    return hi


def _exit_and_correct(margins: np.ndarray, correct: np.ndarray, theta: float):
    # For each sample: did it exit under theta, at which step, and was the
    # stopped prediction correct. margins/correct are [N, T].
    hit = margins > theta
    exited = hit.any(axis=1)
    first = np.argmax(hit, axis=1)  # 0 where no hit; masked by `exited`
    stopped_correct = correct[np.arange(correct.shape[0]), first]
    return exited, first, stopped_correct


def selective_risk_table(margins, correct, thetas, delta: float = 0.05):
    # Produces the columns of supplementary Table S12:
    #   theta | empirical selective risk | certified UCB | coverage.
    margins = np.asarray(margins, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if margins.ndim == 1:
        margins = margins[:, None]
        correct = correct[:, None]
    n_total = margins.shape[0]
    rows = []
    for th in thetas:
        exited, _first, stopped_correct = _exit_and_correct(margins, correct, th)
        n_ex = int(exited.sum())
        errors = int((1.0 - stopped_correct)[exited].sum()) if n_ex > 0 else 0
        emp = (errors / n_ex) if n_ex > 0 else float("nan")
        ucb = bentkus_ucb(errors, n_ex, delta)
        rows.append({"theta": float(th),
                     "empirical_selective_risk": emp,
                     "certified_ucb": ucb,
                     "coverage": n_ex / n_total if n_total else 0.0,
                     "n_exited": n_ex,
                     "errors": errors})
    return rows


def check_risk_monotone(table):
    # Main paper: transferring the guarantee across the theta search needs the
    # selective risk to be non-increasing in theta; we check it on the
    # calibration split rather than assume it. Returns (ok, offending_pairs).
    offending = []
    prev_risk = None
    prev_theta = None
    for row in sorted(table, key=lambda r: r["theta"]):
        risk = row["empirical_selective_risk"]
        if isinstance(risk, float) and math.isnan(risk):
            continue
        if prev_risk is not None and risk > prev_risk + 1e-9:
            offending.append((prev_theta, row["theta"], prev_risk, risk))
        prev_risk, prev_theta = risk, row["theta"]
    return (len(offending) == 0, offending)


def calibrate_theta(margins, correct, alpha_star: float = 0.05,
                    delta: float = 0.05, theta_grid=None):
    # Theorem 2 / Theorem S4: smallest theta whose certified selective risk is
    # at or below alpha_star, with the full sweep needed for Table S12.
    if theta_grid is None:
        theta_grid = np.linspace(0.0, 1.0, 101)
    theta_grid = sorted(float(t) for t in theta_grid)
    table = selective_risk_table(margins, correct, theta_grid, delta)
    theta_hat = None
    for row in table:  # ascending theta -> first satisfier is the smallest
        if row["certified_ucb"] <= alpha_star:
            theta_hat = row["theta"]
            break
    monotone_ok, offending = check_risk_monotone(table)
    return {"theta_hat": theta_hat,
            "alpha_star": alpha_star,
            "delta": delta,
            "table": table,
            "monotone_ok": monotone_ok,
            "offending_pairs": offending}
