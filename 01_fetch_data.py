"""
STEP 1: Fetch stock price, fundamentals, and ESG data.

RUN THIS ON YOUR OWN LAPTOP (needs real internet access to Yahoo Finance).
It will NOT work in a sandboxed/restricted environment.

Output: esg_panel_data.csv
Each row = one (stock, quarter) observation with:
  - fundamentals (PE, ROE, debt/equity, profit margin, beta, revenue growth)
  - ESG scores (environment, social, governance, total)
  - target = forward (next-quarter) return
"""

import yfinance as yf
import pandas as pd
import numpy as np
import time

# ---- 1. Define your stock universe ----
# Nifty-50-ish basket across sectors. Feel free to trim/expand.
TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "MARUTI.NS", "SUNPHARMA.NS", "TITAN.NS",
    "ULTRACEMCO.NS", "WIPRO.NS", "NESTLEIND.NS", "BAJFINANCE.NS", "HCLTECH.NS",
    "ASIANPAINT.NS", "POWERGRID.NS", "NTPC.NS", "TATASTEEL.NS", "ADANIENT.NS",
    "ONGC.NS", "JSWSTEEL.NS", "M&M.NS", "TECHM.NS", "COALINDIA.NS",
]

def get_fundamentals(ticker_obj):
    """
    Compute fundamental ratios manually from raw financial statements,
    since Yahoo's .info endpoint no longer returns full ratio data for
    NSE stocks (confirmed via diagnostic.py).
    """
    try:
        qf = ticker_obj.quarterly_financials  # income statement
        qb = ticker_obj.quarterly_balance_sheet  # balance sheet
    except Exception as e:
        print(f"    (financials unavailable: {e})")
        return {}

    if qf.empty or qb.empty:
        return {}

    def find_row(df, candidates):
        """Financial statement row names vary slightly across companies/versions -- try each."""
        for name in candidates:
            if name in df.index:
                return df.loc[name]
        return None

    net_income = find_row(qf, ["Net Income", "Net Income Common Stockholders", "NetIncome"])
    revenue = find_row(qf, ["Total Revenue", "TotalRevenue", "Operating Revenue"])
    equity = find_row(qb, ["Common Stock Equity", "Stockholders Equity", "Total Equity Gross Minority Interest"])
    debt = find_row(qb, ["Total Debt", "Net Debt"])
    shares = find_row(qb, ["Ordinary Shares Number", "Share Issued"])

    if net_income is None or revenue is None or equity is None or shares is None:
        return {}

    # use most recent quarter for snapshot ratios
    try:
        latest_ni = net_income.iloc[0]
        latest_rev = revenue.iloc[0]
        latest_equity = equity.iloc[0]
        latest_shares = shares.iloc[0]
        latest_debt = debt.iloc[0] if debt is not None else np.nan

        trailing_ni = net_income.iloc[:4].sum()  # trailing 4 quarters
        eps = trailing_ni / latest_shares if latest_shares else np.nan

        profit_margin = latest_ni / latest_rev if latest_rev else np.nan
        roe = trailing_ni / latest_equity if latest_equity else np.nan
        de_ratio = latest_debt / latest_equity if latest_equity else np.nan

        rev_growth = np.nan
        if len(revenue) >= 5 and revenue.iloc[4] != 0:
            rev_growth = (revenue.iloc[0] - revenue.iloc[4]) / abs(revenue.iloc[4])  # YoY

        return {
            "eps_trailing": eps,
            "profitMargins": profit_margin,
            "returnOnEquity": roe,
            "debtToEquity": de_ratio,
            "revenueGrowth": rev_growth,
            "bookValuePerShare": latest_equity / latest_shares if latest_shares else np.nan,
        }
    except Exception as e:
        print(f"    (ratio computation failed: {e})")
        return {}


def compute_beta(ticker_hist, index_hist, window_days=252):
    """Rolling beta of stock vs Nifty index, computed manually from daily returns."""
    stock_ret = ticker_hist["Close"].pct_change()
    index_ret = index_hist["Close"].pct_change()
    aligned = pd.concat([stock_ret, index_ret], axis=1, join="inner").dropna()
    aligned.columns = ["stock", "index"]
    if len(aligned) < 30:
        return np.nan
    cov = aligned["stock"].cov(aligned["index"])
    var = aligned["index"].var()
    return cov / var if var else np.nan


def get_esg_scores(path="esg_scores_manual.csv"):
    """
    Loads manually-compiled ESG scores (ticker, esg_score) since Yahoo's
    sustainability data is dead for NSE stocks. See esg_scores_manual.csv
    template -- fill this in from NSE's Nifty100 ESG Index factsheet or
    company sustainability reports.
    """
    try:
        return pd.read_csv(path).set_index("ticker")["esg_score"].to_dict()
    except FileNotFoundError:
        print(f"  WARNING: {path} not found -- ESG scores will be NaN for all stocks.")
        print(f"  Create this file (see esg_scores_manual_TEMPLATE.csv) before running Step 2.")
        return {}

def get_quarterly_returns(ticker_obj, period="3y"):
    """Resample daily prices to quarterly close, compute forward return per quarter."""
    hist = ticker_obj.history(period=period, interval="1d")
    if hist.empty:
        return pd.DataFrame()
    q_close = hist["Close"].resample("QE").last()
    q_return = q_close.pct_change().shift(-1)  # forward (next-quarter) return
    df = pd.DataFrame({"quarter": q_close.index, "fwd_return": q_return.values})
    return df.dropna()

def main():
    rows = []
    esg_lookup = get_esg_scores()
    index_hist = yf.Ticker("^NSEI").history(period="3y", interval="1d")  # Nifty 50 index for beta calc

    for tkr in TICKERS:
        print(f"Fetching {tkr} ...")
        try:
            t = yf.Ticker(tkr)
            fundamentals = get_fundamentals(t)
            hist = t.history(period="3y", interval="1d")
            beta = compute_beta(hist, index_hist) if not hist.empty else np.nan
            fundamentals["beta"] = beta
            esg_score = esg_lookup.get(tkr, np.nan)

            qret = get_quarterly_returns(t)
            if qret.empty:
                continue
            for _, r in qret.iterrows():
                row = {"ticker": tkr, "quarter": r["quarter"], "fwd_return": r["fwd_return"],
                       "totalEsg": esg_score}
                row.update(fundamentals)
                rows.append(row)
            time.sleep(2)  # be polite to Yahoo's servers -- longer delay reduces rate-limit 404s
        except Exception as e:
            print(f"  skipped {tkr}: {e}")

    panel = pd.DataFrame(rows)
    panel.to_csv("esg_panel_data.csv", index=False)
    print(f"\nSaved {len(panel)} rows to esg_panel_data.csv")
    print(f"ESG data available for {panel['totalEsg'].notna().sum()} / {len(panel)} rows")

if __name__ == "__main__":
    main()