# Trigger-Intensity A/B Evaluation — Tiny Rebuild of an Amazon Paper

**Inspiration:** Tanmoy Das, Dohyeon Lee & Arnab Sinha (Amazon), *"Improving precision of A/B experiments using trigger intensity"* (NeurIPS 2025 CauScien workshop). Paper: https://cdn.amazon.science/76/69/94faa3f840c18b60fa948fd0024b/paper-final-draft.pdf

Built by Ashwitha Bathini. Collaborator: Shajahan Mohammed — engineering review and validation.

## What Amazon published

In many A/B tests the treatment only changes the output for a subset of observations ("triggers" — e.g. product pages where a new image-ranking model orders images differently). Detecting every trigger is expensive at Amazon scale, so the paper models each product's **trigger intensity** rᵢ (share of triggered observations) in a regression `yᵢ = β₀ + β₁rᵢ + β₂Tᵢrᵢ + ηᵢ`, estimates rᵢ from a small random sample of observations per product ("partial knowledge"), and shows the resulting attenuation bias shrinks inversely with the sample size. Empirically they report **38% variance reduction vs CUPED** using 10–70 sampled observations per product, with no detectable bias.

## What this tiny version does

A seeded Monte Carlo simulation (2,000 products × 2,000 replications) of exactly that response model, comparing: naive difference-in-means, CUPED (pre-period covariate), full-knowledge trigger regression, and partial-knowledge trigger regression with m = 1…100 sampled observations per product. Assuming 10,000 observations per product, m = 10 is sampling **0.1%** of observations. A second scenario uses a bimodal trigger-intensity distribution (half of products mostly trigger, half rarely) because the bias turns out to depend strongly on that distribution.

**This is a simulation study** — synthetic data generated from the paper's own model, not Amazon experiment data.

## Verified results (seed 20261211, `results/summary.json`)

Main scenario: r ~ Beta(2,8), mean trigger intensity 0.20, true ATE = 0.100.

| Estimator | Bias (% of ATE) | SE | Variance reduction vs CUPED |
|---|---|---|---|
| Naive difference-in-means | +0.2% | 0.01821 | −20.2% |
| CUPED | +0.2% | 0.01661 | — |
| Trigger, full knowledge | +0.3% | 0.01187 | **+48.9%** |
| Trigger, m=10 (0.1% sampled) | −20.9% | 0.01324 | +36.5% |
| Trigger, m=25 | −9.5% | 0.01287 | +39.9% |
| Trigger, m=50 | −4.9% | 0.01259 | +42.5% |
| Trigger, m=100 | −2.4% | 0.01234 | +44.7% |

Bimodal scenario (mean r = 0.50): m=10 bias is only **−3.9%** with **+43.9%** variance reduction vs CUPED; m=50 bias −0.8%, +59.4%.

### How this compares to the paper's claims

- **Variance reduction: reproduced.** Partial-knowledge trigger regression cuts variance ~36–45% vs CUPED in the main scenario, bracketing the paper's empirical 38%.
- **"Bias → 0 at ≤0.1% sampled": only conditionally reproduced.** At m=10 the bias is −21% when trigger intensity is concentrated at low values (Beta(2,8)), but just −3.9% when products are bimodal (mostly-always / mostly-never trigger). The attenuation factor is roughly E[r²] / (E[r²] + E[r(1−r)]/m), so what matters is not the sampling *fraction* but m relative to how close r is to 0/1. Amazon's production trigger intensities are plausibly closer to the bimodal case, which would explain their "no detectable bias" at 10–70 samples/product. Practitioners should check their own r distribution before trusting small m.
- Bias is always **downward** (attenuation), matching the paper's Theorem 4.3, and shrinks roughly like 1/m.

### Follow-up: skewed bimodal (added 2026-12-14)

After publishing this rebuild, Tanmoy Das shared that the experimental
data behind the paper is closer to bimodal, with a small number of
products triggering and most not triggering. He did not give exact
percentages, so the runs below are a sensitivity set, not a claim
about his distribution.

Same model, estimators, 2,000 products and 2,000 replications as
above (seed 20261214; `run_skewed.py`, `results/skewed_results.json`).

| Scenario | Mean r | Bias at m=10 | Bias at m=25 | Bias at m=70 | Variance reduction vs CUPED at m=10 |
|---|---|---|---|---|---|
| Beta(2,8) | 0.20 | -21.5% | -10.1% | -4.4% | +41.4% |
| Bimodal 50/50: Beta(8,2) / Beta(2,8) | 0.50 | -4.0% | -1.7% | -0.5% | +41.6% |
| Skewed 15/85, same components | 0.29 | -9.3% | -4.0% | -1.6% | +45.2% |
| Skewed 15/85, low group near 0: Beta(9,1) / Beta(1,9) | 0.22 | -5.5% | -2.2% | -0.7% | +73.1% |

Sensitivity to the high-group share (same components): 10% high gives
-11.3% bias at m=10, 20% high gives -7.9%.

What this adds: skew alone does not make small m safe. With the same
Beta(8,2)/Beta(2,8) components, E[r(1-r)] is 0.1455 at every mixture
weight, so attenuation follows E[r^2] / (E[r^2] + E[r(1-r)]/m) and
the simulated biases track that formula closely. The bias gets small
when the low group sits near 0, because then E[r(1-r)] itself falls.
Across the paper's 10 to 70 samples per product, the skewed runs move
from noticeable bias at m=10 to about 2% or less by m=70, which is
consistent with no detectable bias in production data where most
products rarely trigger.

## Limitations

- Simulation from the paper's linear model; real outcomes add heterogeneity (β₂ varying by product), correlated noise, and trigger-detection error, none modeled here.
- CUPED covariate here is a clean pre-period outcome; weaker covariates would make CUPED look worse and the trigger method relatively better.
- Product-level aggregation only; no observation-level weighting.

## Run it

```bash
pip install -r requirements.txt
python run_simulation.py   # writes results/summary.json, estimators.csv, chart
python -m pytest -q        # 5 tests
```
