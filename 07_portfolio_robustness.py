"""STAGE 7: Portfolio-size and transaction-cost sensitivity."""

import pandas as pd
from esg_utils import ARTIFACTS, portfolio_path, read_predictions, risk_metrics, write_json


def main():
    predictions = read_predictions()
    results, paths = [], []
    for model in ("model1", "model2"):
        column = f"predicted_return_{model}"
        for top_n in (5, 10, 15, 20):
            for cost in (0, 10, 25, 50):
                path = portfolio_path(predictions, column, top_n, cost)
                path["model"] = model
                paths.append(path)
                stats = risk_metrics(path.net_return)
                results.append({"model": model, "top_n": top_n, "cost_bps": cost,
                                "mean_turnover": path.turnover.mean(), **stats})
    summary = pd.DataFrame(results)
    summary.to_csv(ARTIFACTS / "robustness_grid.csv", index=False)
    pd.concat(paths, ignore_index=True).to_csv(ARTIFACTS / "robustness_paths.csv", index=False)
    model2 = summary[summary.model.eq("model2")]
    write_json("robustness_summary.json", {
        "scenarios": len(summary),
        "positive_cagr_scenarios_model2": int((model2.cagr > 0).sum()),
        "model2_scenarios": len(model2),
        "best_model2_scenario": model2.loc[model2.sharpe.idxmax()].to_dict(),
    })
    print(f"Stage 7 complete: tested {len(summary)} portfolio configurations")


if __name__ == "__main__":
    main()
