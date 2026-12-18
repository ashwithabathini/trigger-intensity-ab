"""Skewed-bimodal follow-up to trigger-intensity-ab.

Prompted by Tanmoy Das's 2026-12-14 reply: his experimental data is
closer to bimodal, with a small number of products triggering and most
not triggering. He did not give percentages, so this runs a sensitivity
set, not a claim about his exact distribution.

Scenarios (same response model, estimators, n, reps as the published repo):
  beta_2_8          r ~ Beta(2,8)                     mean r 0.20 (reference)
  bimodal_50_50     50% Beta(8,2) / 50% Beta(2,8)    mean r 0.50 (published)
  skewed_15         15% Beta(8,2) / 85% Beta(2,8)    mean r 0.29
  skewed_10         10% Beta(8,2) / 90% Beta(2,8)    mean r 0.26
  skewed_20         20% Beta(8,2) / 80% Beta(2,8)    mean r 0.32
  skewed_extreme_15 15% Beta(9,1) / 85% Beta(1,9)    mean r 0.22
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from trigger_ab.estimators import cuped, naive_dim, trigger_ols  # noqa: E402

N_PRODUCTS = 2000
REPS = 2000
SEED = 20261214
BETA0, BETA1, BETA2, NOISE_SD = 1.0, 2.0, 0.5, 0.3
M_VALUES = (5, 10, 25, 50, 70, 100)


def draw_r(rng, n, scenario):
    if scenario == "beta_2_8":
        return rng.beta(2, 8, n)
    weights = {"bimodal_50_50": 0.50, "skewed_15": 0.15, "skewed_10": 0.10, "skewed_20": 0.20}
    if scenario in weights:
        hi = rng.random(n) < weights[scenario]
        return np.where(hi, rng.beta(8, 2, n), rng.beta(2, 8, n))
    if scenario == "skewed_extreme_15":
        hi = rng.random(n) < 0.15
        return np.where(hi, rng.beta(9, 1, n), rng.beta(1, 9, n))
    raise ValueError(scenario)


def mean_r(scenario):
    return {
        "beta_2_8": 0.20,
        "bimodal_50_50": 0.50,
        "skewed_15": 0.15 * 0.8 + 0.85 * 0.2,
        "skewed_10": 0.10 * 0.8 + 0.90 * 0.2,
        "skewed_20": 0.20 * 0.8 + 0.80 * 0.2,
        "skewed_extreme_15": 0.15 * 0.9 + 0.85 * 0.1,
    }[scenario]


def moments(scenario):
    """Theoretical E[r^2] and E[r(1-r)] for Beta mixtures."""
    def beta_m2(a, b):
        m = a / (a + b)
        v = a * b / ((a + b) ** 2 * (a + b + 1))
        return v + m * m
    if scenario == "beta_2_8":
        e_r2 = beta_m2(2, 8)
    elif scenario == "skewed_extreme_15":
        e_r2 = 0.15 * beta_m2(9, 1) + 0.85 * beta_m2(1, 9)
    else:
        w = {"bimodal_50_50": 0.5, "skewed_15": 0.15, "skewed_10": 0.10, "skewed_20": 0.20}[scenario]
        e_r2 = w * beta_m2(8, 2) + (1 - w) * beta_m2(2, 8)
    mu = mean_r(scenario)
    return e_r2, mu - e_r2  # E[r(1-r)] = E[r] - E[r^2]


def run(scenario):
    rng = np.random.default_rng(SEED)
    mu = mean_r(scenario)
    true_ate = BETA2 * mu
    names = ["naive_dim", "cuped", "trigger_full"] + [f"trigger_m{m}" for m in M_VALUES]
    est = {k: np.empty(REPS) for k in names}
    for rep in range(REPS):
        r = draw_r(rng, N_PRODUCTS, scenario)
        t = rng.integers(0, 2, N_PRODUCTS).astype(float)
        y = BETA0 + BETA1 * r + BETA2 * t * r + rng.normal(0, NOISE_SD, N_PRODUCTS)
        x = BETA0 + BETA1 * r + rng.normal(0, NOISE_SD, N_PRODUCTS)
        est["naive_dim"][rep] = naive_dim(y, t)
        est["cuped"][rep] = cuped(y, t, x)
        est["trigger_full"][rep] = trigger_ols(y, t, r)
        for m in M_VALUES:
            est[f"trigger_m{m}"][rep] = trigger_ols(y, t, rng.binomial(m, r) / m)
    var_cuped = float(np.var(est["cuped"], ddof=1))
    e_r2, e_r1mr = moments(scenario)
    rows = []
    for name in names:
        e = est[name]
        var = float(np.var(e, ddof=1))
        m = int(name.split("_m")[1]) if name.startswith("trigger_m") else None
        # Analytic attenuation approx: E[r^2] / (E[r^2] + E[r(1-r)]/m)
        pred_bias_pct = float(100 * (e_r2 / (e_r2 + e_r1mr / m) - 1)) if m else None
        rows.append({
            "estimator": name,
            "m": m,
            "bias_pct_of_ate": float(100 * (e.mean() - true_ate) / true_ate),
            "bias_mc_se_pct": float(100 * e.std(ddof=1) / np.sqrt(REPS) / true_ate),
            "se": float(np.sqrt(var)),
            "variance_reduction_vs_cuped_pct": float(100 * (1 - var / var_cuped)),
            "analytic_attenuation_bias_pct": pred_bias_pct,
        })
    return {
        "scenario": scenario,
        "mean_trigger_intensity": mu,
        "true_ate": true_ate,
        "E_r2": e_r2,
        "E_r_1minus_r": e_r1mr,
        "estimators": rows,
    }


def main():
    scenarios = ["beta_2_8", "bimodal_50_50", "skewed_15", "skewed_10", "skewed_20", "skewed_extreme_15"]
    out = {
        "seed": SEED, "n_products": N_PRODUCTS, "reps": REPS,
        "note": "Sensitivity set prompted by Tanmoy Das 2026-12-14 description (small number trigger, most do not). Percentages are assumed for sensitivity, not his reported values.",
        "scenarios": [run(s) for s in scenarios],
    }
    Path(__file__).parent / "results" / "skewed_results.json".write_text(json.dumps(out, indent=2))
    for sc in out["scenarios"]:
        print(f"\n{sc['scenario']}  mean_r={sc['mean_trigger_intensity']:.2f}  true_ATE={sc['true_ate']:.3f}  E[r2]={sc['E_r2']:.4f}  E[r(1-r)]={sc['E_r_1minus_r']:.4f}")
        for r in sc["estimators"]:
            if r["estimator"] in ("cuped", "trigger_full") or r["m"] in (10, 25, 50, 70):
                pred = f" pred={r['analytic_attenuation_bias_pct']:+.1f}%" if r["analytic_attenuation_bias_pct"] is not None else ""
                print(f"  {r['estimator']:>14} bias={r['bias_pct_of_ate']:+6.2f}% (mc_se {r['bias_mc_se_pct']:.2f}pp) varred_vs_CUPED={r['variance_reduction_vs_cuped_pct']:+6.1f}%{pred}")


if __name__ == "__main__":
    main()
