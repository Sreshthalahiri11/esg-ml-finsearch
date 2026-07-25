"""Shared constants and dependency-light research utilities."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

FUNDAMENTALS = [
    "eps_trailing", "profitMargins", "returnOnEquity", "debtToEquity",
    "revenueGrowth", "bookValuePerShare", "beta",
]
ESG_FEATURES = FUNDAMENTALS + ["totalEsg"]


def read_panel():
    return pd.read_csv(ROOT / "esg_panel_data.csv", parse_dates=["quarter"]).sort_values(["quarter", "ticker"])


def read_predictions():
    return pd.read_csv(ROOT / "predictions.csv", parse_dates=["quarter"]).sort_values(["quarter", "ticker"])


def regression_metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    error = pred - y
    denominator = np.sum((y - y.mean()) ** 2)
    return {
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "r2": float(1 - np.sum(error ** 2) / denominator) if denominator else None,
        "rank_ic": float(pd.Series(y).rank().corr(pd.Series(pred).rank())),
        "directional_accuracy": float(np.mean(np.sign(y) == np.sign(pred))),
    }


def portfolio_path(df, prediction_col, top_n=10, cost_bps=10):
    rows, previous = [], set()
    for quarter, group in df.groupby("quarter", sort=True):
        chosen = group.nlargest(min(top_n, len(group)), prediction_col)
        names = set(chosen.ticker)
        turnover = 1.0 if not previous else len(names.symmetric_difference(previous)) / (2 * top_n)
        gross = chosen.fwd_return.mean()
        rows.append({
            "quarter": quarter, "top_n": top_n, "cost_bps": cost_bps,
            "gross_return": gross, "net_return": gross - turnover * cost_bps / 10000,
            "benchmark_return": group.fwd_return.mean(), "turnover": turnover,
            "holdings": ", ".join(chosen.ticker.str.replace(".NS", "", regex=False)),
        })
        previous = names
    return pd.DataFrame(rows)


def risk_metrics(returns, periods=4):
    r = pd.Series(returns).dropna()
    wealth = pd.concat([pd.Series([1.0]), (1 + r).cumprod()], ignore_index=True)
    drawdown = wealth / wealth.cummax() - 1
    downside = r[r < 0].std(ddof=1)
    years = len(r) / periods
    return {
        "total_return": float(wealth.iloc[-1] - 1),
        "cagr": float(wealth.iloc[-1] ** (1 / years) - 1) if years else None,
        "annual_volatility": float(r.std(ddof=1) * np.sqrt(periods)),
        "sharpe": float(r.mean() / r.std(ddof=1) * np.sqrt(periods)) if r.std(ddof=1) else None,
        "sortino": float(r.mean() / downside * np.sqrt(periods)) if downside and not np.isnan(downside) else None,
        "max_drawdown": float(drawdown.min()),
        "hit_rate": float((r > 0).mean()),
        "var_95_historical": float(r.quantile(.05)),
    }


def write_json(name, value):
    def clean(x):
        if isinstance(x, (np.integer,)): return int(x)
        if isinstance(x, (np.floating,)): return None if np.isnan(x) else float(x)
        if isinstance(x, pd.Timestamp): return x.isoformat()
        raise TypeError(type(x).__name__)
    path = ARTIFACTS / name
    path.write_text(json.dumps(value, indent=2, default=clean), encoding="utf-8")
    return path
