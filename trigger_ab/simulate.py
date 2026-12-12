"""Seeded Monte Carlo simulation of the paper's response model.

Product-level model (Eq. 1 of the paper):  y_i = b0 + b1*r_i + b2*T_i*r_i + eta_i
where r_i is trigger intensity (share of observations where treatment and
control outputs differ) and the true ATE is b2 * E[r_i].

Partial knowledge: r_i is estimated from m sampled observations per product,
r'_i = Binomial(m, r_i) / m. We assume each product has OBS_PER_PRODUCT
observations in total, so m / OBS_PER_PRODUCT is the sampling fraction.
"""
from dataclasses import dataclass, field

import numpy as np

from .estimators import cuped, naive_dim, trigger_ols

OBS_PER_PRODUCT = 10_000  # so m=10 corresponds to sampling 0.1% of observations


@dataclass
class SimConfig:
    n_products: int = 2_000
    reps: int = 2_000
    seed: int = 20261211
    beta0: float = 1.0
    beta1: float = 2.0
    beta2: float = 0.5
    noise_sd: float = 0.3
    # r_i ~ Beta(a, b): mean 0.20, sd ~0.11 (heterogeneous trigger intensity)
    beta_a: float = 2.0
    beta_b: float = 8.0
    m_values: tuple = (1, 2, 5, 10, 25, 50, 100)
    # "beta": r ~ Beta(2,8), mean 0.20. "bimodal": half of products mostly
    # trigger, half rarely (mixture of Beta(8,2)/Beta(2,8), mean 0.50) —
    # included because attenuation bias depends strongly on the r distribution.
    r_dist: str = "beta"

    @property
    def mean_r(self) -> float:
        return 0.5 if self.r_dist == "bimodal" else self.beta_a / (self.beta_a + self.beta_b)

    @property
    def true_ate(self) -> float:
        return self.beta2 * self.mean_r

    def draw_r(self, rng, n):
        if self.r_dist == "bimodal":
            hi = rng.random(n) < 0.5
            return np.where(hi, rng.beta(8, 2, n), rng.beta(2, 8, n))
        return rng.beta(self.beta_a, self.beta_b, n)


def run_simulation(cfg: SimConfig = SimConfig()) -> dict:
    rng = np.random.default_rng(cfg.seed)
    names = ["naive_dim", "cuped", "trigger_full"] + [f"trigger_m{m}" for m in cfg.m_values]
    estimates = {name: np.empty(cfg.reps) for name in names}

    for rep in range(cfg.reps):
        r = cfg.draw_r(rng, cfg.n_products)
        t = rng.integers(0, 2, cfg.n_products).astype(float)
        eta = rng.normal(0, cfg.noise_sd, cfg.n_products)
        y = cfg.beta0 + cfg.beta1 * r + cfg.beta2 * t * r + eta
        # CUPED covariate: pre-period outcome (same trigger structure, no treatment)
        x = cfg.beta0 + cfg.beta1 * r + rng.normal(0, cfg.noise_sd, cfg.n_products)

        estimates["naive_dim"][rep] = naive_dim(y, t)
        estimates["cuped"][rep] = cuped(y, t, x)
        estimates["trigger_full"][rep] = trigger_ols(y, t, r)
        for m in cfg.m_values:
            r_hat = rng.binomial(m, r) / m
            estimates[f"trigger_m{m}"][rep] = trigger_ols(y, t, r_hat)

    rows = []
    var_cuped = float(np.var(estimates["cuped"], ddof=1))
    var_naive = float(np.var(estimates["naive_dim"], ddof=1))
    for name in names:
        est = estimates[name]
        var = float(np.var(est, ddof=1))
        m = int(name.split("_m")[1]) if name.startswith("trigger_m") else None
        rows.append({
            "estimator": name,
            "m_sampled_per_product": m,
            "sampling_fraction_pct": (100 * m / OBS_PER_PRODUCT) if m else None,
            "mean_estimate": float(est.mean()),
            "bias": float(est.mean() - cfg.true_ate),
            "bias_pct_of_ate": float(100 * (est.mean() - cfg.true_ate) / cfg.true_ate),
            "variance": var,
            "se": float(np.sqrt(var)),
            "rmse": float(np.sqrt(np.mean((est - cfg.true_ate) ** 2))),
            "variance_reduction_vs_naive_pct": float(100 * (1 - var / var_naive)),
            "variance_reduction_vs_cuped_pct": float(100 * (1 - var / var_cuped)),
        })
    return {
        "config": {k: getattr(cfg, k) for k in
                   ("n_products", "reps", "seed", "beta0", "beta1", "beta2",
                    "noise_sd", "beta_a", "beta_b")},
        "obs_per_product_assumed": OBS_PER_PRODUCT,
        "true_ate": cfg.true_ate,
        "mean_trigger_intensity": cfg.mean_r,
        "r_dist": cfg.r_dist,
        "estimators": rows,
    }
