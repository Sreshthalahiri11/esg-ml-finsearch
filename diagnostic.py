"""
DIAGNOSTIC: run this to see which Yahoo Finance data sources actually work
right now. Copy-paste the full output back to Claude.
"""

import yfinance as yf

t = yf.Ticker("RELIANCE.NS")

print("=== 1. Price history ===")
try:
    h = t.history(period="5d")
    print("OK" if not h.empty else "EMPTY", "\n", h.tail(2))
except Exception as e:
    print("FAILED:", e)

print("\n=== 2. .info (fundamentals) ===")
try:
    info = t.info
    print("OK, keys sample:", list(info.keys())[:5] if info else "EMPTY DICT")
except Exception as e:
    print("FAILED:", e)

print("\n=== 3. .fast_info ===")
try:
    fi = t.fast_info
    print("OK:", dict(fi))
except Exception as e:
    print("FAILED:", e)

print("\n=== 4. quarterly_financials ===")
try:
    qf = t.quarterly_financials
    print("OK" if not qf.empty else "EMPTY")
    print(qf.index.tolist()[:10] if not qf.empty else "")
except Exception as e:
    print("FAILED:", e)

print("\n=== 5. quarterly_balance_sheet ===")
try:
    qb = t.quarterly_balance_sheet
    print("OK" if not qb.empty else "EMPTY")
    print(qb.index.tolist()[:10] if not qb.empty else "")
except Exception as e:
    print("FAILED:", e)

print("\n=== 6. sustainability (ESG) ===")
try:
    s = t.sustainability
    print("OK" if s is not None and not s.empty else "EMPTY/None")
    print(s if s is not None else "")
except Exception as e:
    print("FAILED:", e)
