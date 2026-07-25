"""
STEP 3: Backtest both models with turnover and transaction costs.

Input: predictions.csv (from 02_train_models.py)
Output: printed performance summary (CAGR, Sharpe, max drawdown)
"""

import pandas as pd
import numpy as np

TOP_N = 10
TRANSACTION_COST_BPS = 10

def load_predictions(path="predictions.csv"):
    return pd.read_csv(path, parse_dates=["quarter"])

def quarterly_portfolio_return(df, prediction_col, top_n=TOP_N,
                               transaction_cost_bps=TRANSACTION_COST_BPS):
    """Equal-weight top-N backtest with one-way turnover costs."""
    results = []
    previous = set()
    for q, group in df.groupby("quarter"):
        top_stocks = group.sort_values(prediction_col, ascending=False).head(top_n)
        selected = set(top_stocks["ticker"])
        # First formation trades the whole portfolio; later periods trade names
        # entering and leaving. Divide symmetric difference by 2N for one-way turnover.
        turnover = 1.0 if not previous else len(selected.symmetric_difference(previous)) / (2 * top_n)
        cost = turnover * transaction_cost_bps / 10_000
        port_return = top_stocks["fwd_return"].mean()
        bench_return = group["fwd_return"].mean()  # equal-weight all stocks that quarter
        results.append({
            "quarter": q, "gross_return": port_return,
            "net_return": port_return - cost, "benchmark_return": bench_return,
            "turnover": turnover, "cost": cost,
            "holdings": ", ".join(top_stocks["ticker"].str.replace(".NS", "", regex=False)),
        })
        previous = selected
    return pd.DataFrame(results).sort_values("quarter")

def performance_stats(returns, label, periods_per_year=4):
    returns = returns.dropna()
    cumulative = pd.concat([pd.Series([1.0]), (1 + returns).cumprod()], ignore_index=True)
    n_years = len(returns) / periods_per_year
    cagr = cumulative.iloc[-1] ** (1 / n_years) - 1 if n_years > 0 else np.nan
    sharpe = (returns.mean() / returns.std()) * np.sqrt(periods_per_year) if returns.std() > 0 else np.nan
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    max_dd = drawdown.min()

    print(f"\n--- {label} ---")
    print(f"CAGR:          {cagr:.2%}")
    print(f"Sharpe ratio:  {sharpe:.2f}")
    print(f"Max drawdown:  {max_dd:.2%}")
    print(f"Total periods: {len(returns)}")
    return {"cagr": cagr, "sharpe": sharpe, "max_dd": max_dd}

def main():
    df = load_predictions()
    perf2 = quarterly_portfolio_return(df, "predicted_return_model2")
    perf1 = quarterly_portfolio_return(df, "predicted_return_model1")

    comparison = perf2[["quarter", "gross_return", "net_return", "benchmark_return",
                        "turnover"]].copy()
    comparison["model1_net_return"] = perf1["net_return"]
    print("Quarterly returns (10 bps transaction cost):")
    print(comparison.to_string(index=False))

    p_stats = performance_stats(perf2["net_return"], "ESG-ML PORTFOLIO (top-10, net)")
    m1_stats = performance_stats(perf1["net_return"], "FUNDAMENTALS PORTFOLIO (top-10, net)")
    b_stats = performance_stats(perf2["benchmark_return"], "BENCHMARK (equal-weight)")
    perf2.to_csv("backtest_results.csv", index=False)

    print("\n=== HEADLINE RESULT ===")
    print(f"Portfolio CAGR: {p_stats['cagr']:.2%}   vs   Benchmark CAGR: {b_stats['cagr']:.2%}")
    print(f"Portfolio Sharpe: {p_stats['sharpe']:.2f}   vs   Benchmark Sharpe: {b_stats['sharpe']:.2f}")
    print(f"Fundamentals-only Sharpe: {m1_stats['sharpe']:.2f}")
    print("Saved backtest_results.csv")

if __name__ == "__main__":
    main()
