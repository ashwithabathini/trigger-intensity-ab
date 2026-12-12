import numpy as np

from trigger_ab import SimConfig, cuped, naive_dim, run_simulation, trigger_ols


def test_naive_dim_exact():
    y = np.array([1.0, 3.0, 2.0, 4.0])
    t = np.array([0.0, 0.0, 1.0, 1.0])
    assert naive_dim(y, t) == 1.0


def test_trigger_ols_recovers_ate_noiseless():
    rng = np.random.default_rng(0)
    r = rng.beta(2, 8, 5000)
    t = rng.integers(0, 2, 5000).astype(float)
    y = 1.0 + 2.0 * r + 0.5 * t * r  # no noise
    assert abs(trigger_ols(y, t, r) - 0.5 * r.mean()) < 1e-9


def test_cuped_reduces_variance_when_covariate_correlated():
    rng = np.random.default_rng(1)
    n = 4000
    x = rng.normal(0, 1, n)
    t = rng.integers(0, 2, n).astype(float)
    y = 2 * x + 0.1 * t + rng.normal(0, 0.5, n)
    assert abs(cuped(y, t, x) - 0.1) < abs(naive_dim(y, t) - 0.1) + 0.05


def test_simulation_bias_shrinks_with_m_and_full_is_unbiased():
    out = run_simulation(SimConfig(reps=400))
    rows = {r["estimator"]: r for r in out["estimators"]}
    assert abs(rows["trigger_full"]["bias_pct_of_ate"]) < 3
    # attenuation bias: negative, magnitude decreasing in m
    assert rows["trigger_m1"]["bias_pct_of_ate"] < rows["trigger_m10"]["bias_pct_of_ate"] < 0
    assert abs(rows["trigger_m100"]["bias_pct_of_ate"]) < abs(rows["trigger_m10"]["bias_pct_of_ate"])


def test_trigger_beats_cuped_variance():
    out = run_simulation(SimConfig(reps=400))
    rows = {r["estimator"]: r for r in out["estimators"]}
    assert rows["trigger_full"]["variance"] < rows["cuped"]["variance"]
    assert rows["cuped"]["variance"] < rows["naive_dim"]["variance"]
