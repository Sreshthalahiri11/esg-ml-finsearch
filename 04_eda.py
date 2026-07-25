"""STAGE 4: Exploratory data analysis and data-quality audit."""

import numpy as np
import pandas as pd
from esg_utils import ARTIFACTS, ESG_FEATURES, read_panel, write_json


def main():
    df = read_panel()
    numeric = ESG_FEATURES + ["fwd_return"]
    summary = df[numeric].describe().T
    summary["missing_pct"] = df[numeric].isna().mean() * 100
    summary.to_csv(ARTIFACTS / "eda_summary.csv")
    df[numeric].corr(method="spearman").to_csv(ARTIFACTS / "spearman_correlations.csv")

    esg_quintile = pd.qcut(df["totalEsg"], 5, duplicates="drop")
    quintiles = df.assign(esg_quintile=esg_quintile).groupby(
        "esg_quintile", observed=True
    ).agg(observations=("fwd_return", "size"), mean_return=("fwd_return", "mean"),
          median_return=("fwd_return", "median"), volatility=("fwd_return", "std"),
          mean_esg=("totalEsg", "mean")).reset_index()
    quintiles["esg_quintile"] = quintiles["esg_quintile"].astype(str)
    quintiles.to_csv(ARTIFACTS / "esg_quintile_returns.csv", index=False)

    quality = {
        "observations": len(df), "stocks": df.ticker.nunique(),
        "quarters": df.quarter.nunique(), "start": df.quarter.min(),
        "end": df.quarter.max(), "duplicate_stock_quarters": int(df.duplicated(["ticker", "quarter"]).sum()),
        "esg_coverage": df.totalEsg.notna().mean(),
        "missing_pct": (df.isna().mean() * 100).round(2).to_dict(),
        "return_outliers_abs_gt_50pct": int((df.fwd_return.abs() > .5).sum()),
    }
    write_json("data_quality.json", quality)
    print("Stage 4 complete: EDA tables and data-quality audit saved to artifacts/")


if __name__ == "__main__":
    main()
