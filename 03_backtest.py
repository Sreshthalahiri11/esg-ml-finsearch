"""
STEP 3: Backtest a simple strategy -- each quarter, buy the top-10 stocks
ranked by Model 2's predicted return, hold for the quarter, rebalance.
Compare against an equal-weight "buy everything" benchmark.

Input: predictions.csv (from 02_train_models.py)
Output: printed performance summary (CAGR, Sharpe, max drawdown)
"""

import pandas as pd
import numpy as np

TOP_N = 10

def load_predictions(path="predictions.csv"):
    return pd.read_csv(path, parse_dates=["quarter"])

def quarterly_portfolio_return(df, top_n=TOP_N):
    """For each quarter, pick top-N stocks by predicted return, average their ACTUAL return."""
    results = []
    for q, group in df.groupby("quarter"):
        top_stocks = group.sort_values("predicted_return_model2", ascending=False).head(top_n)
        port_return = top_stocks["fwd_return"].mean()
        bench_return = group["fwd_return"].mean()  # equal-weight all stocks that quarter
        results.append({"quarter": q, "portfolio_return": port_return, "benchmark_return": bench_return})
    return pd.DataFrame(results).sort_values("quarter")

def performance_stats(returns, label, periods_per_year=4):
    returns = returns.dropna()
    cumulative = (1 + returns).cumprod()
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
    perf = quarterly_portfolio_return(df)

    print("Quarterly returns:")
    print(perf.to_string(index=False))

    p_stats = performance_stats(perf["portfolio_return"], "ESG-ML PORTFOLIO (top-10, Model 2 ranked)")
    b_stats = performance_stats(perf["benchmark_return"], "BENCHMARK (equal-weight, all stocks)")

    print("\n=== HEADLINE RESULT ===")
    print(f"Portfolio CAGR: {p_stats['cagr']:.2%}   vs   Benchmark CAGR: {b_stats['cagr']:.2%}")
    print(f"Portfolio Sharpe: {p_stats['sharpe']:.2f}   vs   Benchmark Sharpe: {b_stats['sharpe']:.2f}")

if __name__ == "__main__":
    main()
