"""STAGE 8: Risk statistics, contribution, and ESG-bucket attribution."""

import pandas as pd
from esg_utils import ARTIFACTS, portfolio_path, read_panel, read_predictions, risk_metrics, write_json


def main():
    pred, panel = read_predictions(), read_panel()
    path = portfolio_path(pred, "predicted_return_model2", 10, 10)
    comparison = {
        "esg_model": risk_metrics(path.net_return),
        "benchmark": risk_metrics(path.benchmark_return),
    }
    write_json("risk_metrics.json", comparison)

    ranked = pred.copy()
    ranked["selected"] = ranked.groupby("quarter").predicted_return_model2.rank(
        method="first", ascending=False) <= 10
    selected = ranked[ranked.selected].merge(
        panel[["ticker", "quarter", "totalEsg"]], on=["ticker", "quarter"], how="left"
    )
    selected["esg_bucket"] = pd.cut(
        selected.totalEsg, [-float("inf"), 50, 65, float("inf")],
        labels=["Low ESG", "Medium ESG", "High ESG"])
    attribution = selected.groupby("esg_bucket", observed=True).agg(
        selections=("ticker", "size"), mean_weight=("ticker", lambda x: len(x) / len(selected)),
        mean_return=("fwd_return", "mean"), contribution=("fwd_return", lambda x: x.sum() / (10 * path.shape[0])),
    ).reset_index()
    attribution.to_csv(ARTIFACTS / "esg_bucket_attribution.csv", index=False)
    stock = selected.groupby("ticker").agg(
        selections=("ticker", "size"), mean_return=("fwd_return", "mean"),
        contribution=("fwd_return", lambda x: x.sum() / (10 * path.shape[0])),
    ).sort_values("contribution", ascending=False).reset_index()
    stock.to_csv(ARTIFACTS / "stock_attribution.csv", index=False)
    print("Stage 8 complete: risk and holdings attribution saved")


if __name__ == "__main__":
    main()
