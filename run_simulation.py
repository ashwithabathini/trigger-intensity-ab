"""Run the simulation, write results/summary.json, CSV and charts."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from trigger_ab import SimConfig, run_simulation

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    out = run_simulation()
    out["bimodal_scenario"] = run_simulation(SimConfig(r_dist="bimodal"))
    (RESULTS / "summary.json").write_text(json.dumps(out, indent=2))

    rows = out["estimators"]
    with open(RESULTS / "estimators.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    partial = [r for r in rows if r["m_sampled_per_product"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot([r["m_sampled_per_product"] for r in partial],
                 [r["bias_pct_of_ate"] for r in partial], marker="o")
    axes[0].axhline(0, color="grey", lw=0.8)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("m sampled observations per product (log scale)")
    axes[0].set_ylabel("Bias (% of true ATE)")
    axes[0].set_title("Partial-knowledge bias shrinks with m")

    labels = ["naive_dim", "cuped", "trigger_full", "trigger_m10", "trigger_m50"]
    ses = [next(r["se"] for r in rows if r["estimator"] == lab) for lab in labels]
    axes[1].bar(labels, ses)
    axes[1].set_ylabel("Standard error of ATE estimate")
    axes[1].set_title("Precision by estimator")
    axes[1].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(RESULTS / "bias_and_precision.png", dpi=150)

    print(f"True ATE = {out['true_ate']:.4f}")
    for r in out["bimodal_scenario"]["estimators"]:
        if r["estimator"] in ("cuped", "trigger_full", "trigger_m10", "trigger_m50"):
            print(f"bimodal {r['estimator']:>12}  bias%={r['bias_pct_of_ate']:+7.2f}  "
                  f"var-red vs CUPED={r['variance_reduction_vs_cuped_pct']:+6.1f}%")
    for r in rows:
        print(f"{r['estimator']:>14}  bias%={r['bias_pct_of_ate']:+7.2f}  "
              f"SE={r['se']:.5f}  var-red vs CUPED={r['variance_reduction_vs_cuped_pct']:+6.1f}%")


if __name__ == "__main__":
    main()
