# ESG Alpha Lab

An end-to-end research project testing whether ESG information improves
next-quarter return forecasts and portfolio ranking for Indian large-cap
equities.

## Ten-stage research pipeline

| Stage | Script | Output |
|---|---|---|
| 1. Data collection | `01_fetch_data.py` | Quarterly stock–fundamental–ESG panel |
| 2. Model training | `02_train_models.py` | Matched baseline and ESG predictions |
| 3. Backtest | `03_backtest.py` | Cost-adjusted top-10 portfolio |
| 4. EDA | `04_eda.py` | Quality audit, correlations, ESG quintiles |
| 5. Validation | `05_validate_models.py` | Six-quarter expanding-window forecasts |
| 6. Explainability | `06_explainability.py` | Permutation importance and ESG response |
| 7. Robustness | `07_portfolio_robustness.py` | 32 size/cost scenarios |
| 8. Risk attribution | `08_risk_attribution.py` | Risk and holdings contribution |
| 9. Dashboard | `09_dashboard.py` | Interactive browser scenario lab |
| 10. Final report | `10_generate_report.py` | Submission-ready research report |

## Run

```powershell
python -m pip install -r requirements.txt
python run_pipeline.py
```

The checked-in panel and predictions allow offline analysis. Stage 1 is only
needed when refreshing Yahoo Finance data.

Open `report/index.html` for the final narrative, `dashboard/index.html` for
interactive scenario testing, and `artifacts/` for auditable CSV/JSON evidence.

## Method and interpretation

- 30 Nifty large-cap stocks; 12 quarterly observations per stock
- Target: next-quarter price return
- Baseline: EPS, margin, ROE, leverage, growth, book value and beta
- Treatment: baseline plus ESG score
- Chronological holdout and expanding-window validation
- Equal-weight top-N portfolio with explicit one-way transaction costs

The short holdout portfolio is encouraging, but absolute-return R² is negative
and the longer walk-forward test does not show a stable ESG advantage. ESG is
therefore reported as an exploratory ranking feature—not a proven source of
alpha. Static manual ESG scores, short history and survivorship bias limit
inference. This is research, not investment advice.
