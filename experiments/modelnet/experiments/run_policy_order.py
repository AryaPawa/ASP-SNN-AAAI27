from __future__ import annotations

import argparse, copy, csv, json, os, sys
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from asp.datasets import build_dataset
from asp.eval import collect
from asp.model import ASPConfig, ASPModel
from asp.train import train_model
from asp import anytime as AT
from asp.metrics import welch_ttest, ci95
from asp.calibrate import build_calib_loader, calibrate_theta_on_calib
from asp.oracle import collect_oracle, collect_with_policy


# T24 (AAAI checklist): the significance of any reported improvement must be
# judged with an appropriate statistical test. These helpers turn the raw
# per-seed / per-sample outputs into p-values and confidence intervals so the
# learned-vs-random and learned-vs-fps gaps carry a test, not just a mean.
def per_sample_correct(raw: dict, k: int,
                       readout: str = "mean_prefix") -> np.ndarray:
    # Per-sample 0/1 correctness at anytime budget k, under the same readout the
    # model deploys (T11): mean of logits up to k, or the single k-th step.
    from asp.metrics import prefix_readout
    preds = prefix_readout(raw["logits"], int(k), readout).argmax(-1)
    return (preds == raw["labels"]).detach().cpu().numpy().astype(np.float64)


def paired_bootstrap(a: np.ndarray, b: np.ndarray,
                     n_boot: int = 10000, seed: int = 0) -> dict:
    # Paired bootstrap over test samples: a, b are aligned per-sample
    # correctness arrays for the two policies on the SAME samples (and seeds),
    # so the difference is paired. Far better powered than a 3-point t-test.
    rng = np.random.default_rng(seed)
    n = len(a)
    diff = a - b
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2.0 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"mean_diff_pct": float(diff.mean() * 100),
            "boot_ci95_lo_pct": float(lo * 100),
            "boot_ci95_hi_pct": float(hi * 100),
            "p_bootstrap": float(min(p, 1.0)), "n_samples": int(n)}


def make_loaders(cfg):
    tr = build_dataset(cfg["dataset"], "train", dict(cfg))
    te = build_dataset(cfg["dataset"], "test", dict(cfg))
    bs, nw = cfg.get("batch_size", 64), cfg.get("num_workers", 0)
    return (DataLoader(tr, bs, shuffle=True, num_workers=nw, drop_last=True),
            DataLoader(te, bs, shuffle=False, num_workers=nw))


def train_one(cfg, policy, tr, te, device):
    c = copy.deepcopy(cfg); c["policy"] = policy
    model = ASPModel(ASPConfig.from_dict(c)).to(device)
    model, _ = train_model(c, tr, te, device)
    return model


def main():
    # The report contains theta glyphs; a cp1252 Windows console would raise on
    # print(). Prefer UTF-8 stdout, degrading gracefully where unavailable.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results")
    ap.add_argument("--test", choices=["ttest", "bootstrap"], default="ttest",
                    help="significance test for policy comparisons (T24). "
                         "'ttest' = Welch across seeds; 'bootstrap' = paired "
                         "bootstrap over test samples (better powered at n=3).")
    a = ap.parse_args()

    base = yaml.safe_load(open(a.base))
    exp = yaml.safe_load(open(a.exp))
    if a.epochs:
        base["epochs"] = a.epochs
    seeds = a.seeds if a.seeds is not None else base.get("seeds", [0, 1, 2])
    ks = exp.get("anytime_ks", [1, 2, 3, 4, 6, 8, 12, 16])
    thetas = exp.get("eval_thetas", [0.2, 0.3, 0.4, 0.5])
    readout = base.get("exit_readout", "mean_prefix")  # T11 paper default
    dev = a.device
    out_dir = os.path.join(a.out, exp["experiment"], base["dataset"])
    os.makedirs(out_dir, exist_ok=True)

    RULES = ["learned", "random", "fps_order", "oracle", "swap_random", "swap_fps"]
    bucket = {r: [] for r in RULES}
    flat_rows = []
    # T24: accumulate per-sample correctness for the compared policies, across
    # seeds, so a paired bootstrap over test samples is available.
    SIG_RULES = ["learned", "random", "fps_order"]
    psc = {r: {k: [] for k in ks} for r in SIG_RULES}
    theta_hats = []  # T9: calibrated exit threshold per seed

    for seed in seeds:
        print(f"\n########## seed {seed} ##########", flush=True)
        torch.manual_seed(seed)
        tr, te = make_loaders(base)

        m_learned = train_one(base, "ssp",    tr, te, dev)
        m_random  = train_one(base, "random", tr, te, dev)
        m_fps     = train_one(base, "fixed",  tr, te, dev)

        # T9: certify theta for the learned policy on the held-out calibration
        # split (never from YAML, never on test). One calibration.json per seed.
        theta_hat, _ = calibrate_theta_on_calib(
            m_learned, build_calib_loader(base), dev, base, out_dir=out_dir,
            filename=f"seed{seed}_calibration.json")
        theta_hats.append(theta_hat)

        raws = {
            "learned":   collect(m_learned, te, dev),
            "random":    collect(m_random,  te, dev),
            "fps_order": collect(m_fps,     te, dev),

            "oracle":      collect_oracle(m_learned, te, dev),
            "swap_random": collect_with_policy(m_learned, te, dev, "random"),
            "swap_fps":    collect_with_policy(m_learned, te, dev, "fixed"),
        }

        for rule, raw in raws.items():
            s = AT.summarize_rule(raw, thetas, ks, readout)
            s.update({"rule": rule, "seed": seed})
            bucket[rule].append(s)
            if rule in psc:
                for k in ks:
                    psc[rule][k].append(per_sample_correct(raw, k, readout))
            row = {"experiment": exp["experiment"], "dataset": base["dataset"],
                   "rule": rule, "seed": seed, "acc_full_K": s["acc_full_K"]}
            row.update({f"acc@{k}": s["anytime"][k] for k in ks})
            for tr_ in s["theta_rows"]:
                row[f"tau@{tr_['theta']}"] = tr_["tau_bar"]
                row[f"acc@theta{tr_['theta']}"] = tr_["acc_theta"]
            flat_rows.append(row)
        json.dump(raws and {r: {"seed": seed} for r in raws},
                  open(os.path.join(out_dir, f"seed{seed}_done.json"), "w"))

    if flat_rows:
        keys = sorted({k for r in flat_rows for k in r})
        with open(os.path.join(out_dir, "rows.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(flat_rows)

    def agg(rule, field_getter):
        vals = [field_getter(s) for s in bucket[rule]]
        return np.mean(vals), np.std(vals)

    # T24: significance of learned-vs-random and learned-vs-fps at every k.
    n_seeds = len(seeds)
    comparisons = [("learned", "random"), ("learned", "fps_order")]
    sig_rows = []
    sig_lines = ["", "=" * 110,
                 f"STATISTICAL SIGNIFICANCE (T24) — test={a.test}, "
                 f"n_seeds={n_seeds}", "=" * 110]
    if n_seeds < 2:
        sig_lines.append("  (need >=2 seeds for a variance estimate; skipping)")
    for a_rule, b_rule in comparisons:
        if not bucket[a_rule] or not bucket[b_rule]:
            continue
        for k in ks:
            a_vals = [s["anytime"][k] * 100 for s in bucket[a_rule]]
            b_vals = [s["anytime"][k] * 100 for s in bucket[b_rule]]
            tt = welch_ttest(a_vals, b_vals)
            ca, cb = ci95(a_vals), ci95(b_vals)
            row = {"comparison": f"{a_rule}_vs_{b_rule}", "k": k,
                   "mean_A_pct": ca["mean"], "ci95_A_pct": ca["ci95"],
                   "mean_B_pct": cb["mean"], "ci95_B_pct": cb["ci95"],
                   "mean_diff_pct": tt["mean_diff"], "t": tt["t"],
                   "p_ttest_normal_approx": tt["p_normal_approx"],
                   "p_bootstrap": "", "boot_ci95_lo_pct": "",
                   "boot_ci95_hi_pct": "", "n_boot_samples": ""}
            if a.test == "bootstrap" and psc[a_rule][k] and psc[b_rule][k]:
                arr_a = np.concatenate(psc[a_rule][k])
                arr_b = np.concatenate(psc[b_rule][k])
                bs = paired_bootstrap(arr_a, arr_b)
                row.update({"p_bootstrap": bs["p_bootstrap"],
                            "boot_ci95_lo_pct": bs["boot_ci95_lo_pct"],
                            "boot_ci95_hi_pct": bs["boot_ci95_hi_pct"],
                            "n_boot_samples": bs["n_samples"]})
            sig_rows.append(row)
            if a.test == "bootstrap" and row["p_bootstrap"] != "":
                sig_lines.append(
                    f"  {a_rule:>7} vs {b_rule:<9} @k={k:<2}: "
                    f"diff={row['mean_diff_pct']:+5.2f}pp  "
                    f"boot95%=[{row['boot_ci95_lo_pct']:+5.2f},"
                    f"{row['boot_ci95_hi_pct']:+5.2f}]  "
                    f"p_boot={row['p_bootstrap']:.4f}")
            else:
                sig_lines.append(
                    f"  {a_rule:>7} vs {b_rule:<9} @k={k:<2}: "
                    f"diff={row['mean_diff_pct']:+5.2f}pp  "
                    f"t={row['t']:+5.2f}  p~={row['p_ttest_normal_approx']:.4f}")
    sig_lines.append(
        "  Caveat (supp. §I): with n=3 seeds a standard-deviation estimate "
        "carries ~40% relative error; treat the Welch p-values as indicative "
        "and prefer --test bootstrap for a per-sample-powered comparison.")
    valid_theta = [t for t in theta_hats if t is not None]
    if valid_theta:
        sig_lines.append(
            f"  Calibrated theta_hat (T9, per seed): {valid_theta}  "
            f"(alpha*={base.get('alpha_star', 0.05)}, "
            f"delta={base.get('delta', 0.05)}); see seed*_calibration.json")
    if sig_rows:
        sig_keys = list(sig_rows[0].keys())
        with open(os.path.join(out_dir, "significance.csv"), "w", newline="",
                  encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=sig_keys)
            w.writeheader(); w.writerows(sig_rows)

    lines = []
    lines.append("=" * 110)
    lines.append(f"TABLE S4 (real data) — {base['dataset']}  M={base['k_slices']}  "
                 f"seeds={seeds}  epochs={base['epochs']}")
    lines.append("Accuracy@k anytime curve (mean±std %).  tau-bar forced < M via low theta.")
    lines.append("=" * 110)
    hdr = "rule".ljust(13) + "".join(f"  acc@{k:<2}".ljust(11) for k in ks) + "  acc@K"
    lines.append(hdr); lines.append("-" * len(hdr))
    order = ["fps_order", "random", "learned", "oracle", "swap_random", "swap_fps"]
    for rule in order:
        if not bucket[rule]:
            continue
        cells = []
        for k in ks:
            mu, sd = agg(rule, lambda s, k=k: s["anytime"][k] * 100)
            cells.append(f"{mu:5.1f}±{sd:3.1f}".ljust(11))
        mu, sd = agg(rule, lambda s: s["acc_full_K"] * 100)
        lines.append(rule.ljust(13) + "  " + "  ".join(cells) + f"  {mu:4.1f}±{sd:3.1f}")
    lines.append("-" * len(hdr))

    lines.append("\nEarly-exit view (tau-bar | acc@theta), mean±std:")
    th_hdr = "rule".ljust(13) + "".join(f"  θ={t}: taū / acc".ljust(20) for t in thetas)
    lines.append(th_hdr)
    for rule in order:
        if not bucket[rule]:
            continue
        cells = []
        for i, t in enumerate(thetas):
            tmu, tsd = agg(rule, lambda s, i=i: s["theta_rows"][i]["tau_bar"])
            amu, asd = agg(rule, lambda s, i=i: s["theta_rows"][i]["acc_theta"] * 100)
            cells.append(f"{tmu:4.1f} / {amu:4.1f}".ljust(20))
        lines.append(rule.ljust(13) + "".join(cells))

    kk = ks[2] if len(ks) > 2 else ks[0]
    def m(rule): return agg(rule, lambda s: s["anytime"][kk] * 100)[0]
    lines.append("\n" + "=" * 110)
    lines.append(f"HEADLINE @k={kk}:  fps={m('fps_order'):.1f}  random={m('random'):.1f}  "
                 f"learned={m('learned'):.1f}  oracle={m('oracle'):.1f}")
    lines.append(f"  learned−random = {m('learned')-m('random'):+.1f} pp    "
                 f"oracle−learned = {m('oracle')-m('learned'):+.1f} pp    "
                 f"oracle−random = {m('oracle')-m('random'):+.1f} pp")
    lines.append("  Interpretation:")
    lines.append("    learned>random>fps beyond seed noise  -> THESIS VALIDATED")
    lines.append("    oracle>>random≈learned                -> structure exists, POLICY UNDERPOWERED")
    lines.append("    oracle≈random                         -> selection doesn't help at this M -> pivot")
    lines.append("=" * 110)
    lines.extend(sig_lines)
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(out_dir, "table_s4.txt"), "w",
              encoding="utf-8") as f:
        f.write(report)
    wrote = "rows.csv, table_s4.txt" + (", significance.csv" if sig_rows else "")
    print("\nwrote:", wrote, "in", out_dir)

if __name__ == "__main__":
    main()
