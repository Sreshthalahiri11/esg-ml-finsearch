"""
STEP 2: Train Model 1 (fundamentals only) vs Model 2 (fundamentals + ESG)
and compare which predicts next-quarter stock returns better.

Input: esg_panel_data.csv (from 01_fetch_data.py)
Output: predictions.csv (used by 03_backtest.py), printed comparison metrics
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.impute import SimpleImputer

FUNDAMENTAL_COLS = ["eps_trailing", "profitMargins", "returnOnEquity",
                     "debtToEquity", "revenueGrowth", "bookValuePerShare", "beta"]
ESG_COLS = ["totalEsg"]

def load_data(path="esg_panel_data.csv"):
    df = pd.read_csv(path, parse_dates=["quarter"])
    return df.sort_values("quarter")

def time_based_split(df, test_frac=0.2):
    """Split by time, not randomly -- avoids lookahead bias."""
    cutoff_idx = int(len(df) * (1 - test_frac))
    cutoff_date = df["quarter"].sort_values().iloc[cutoff_idx]
    train = df[df["quarter"] < cutoff_date]
    test = df[df["quarter"] >= cutoff_date]
    return train, test

def prep_features(train, test, cols):
    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(train[cols])
    X_test = imputer.transform(test[cols])
    return X_train, X_test

def train_and_eval(train, test, feature_cols, label):
    X_train, X_test = prep_features(train, test, feature_cols)
    y_train, y_test = train["fwd_return"], test["fwd_return"]

    model = RandomForestRegressor(n_estimators=300, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    r2 = r2_score(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    print(f"\n--- {label} ---")
    print(f"Features used: {feature_cols}")
    print(f"R^2 on test set:   {r2:.4f}")
    print(f"RMSE on test set:  {rmse:.4f}")

    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("Feature importances:")
    print(importances.to_string())

    return model, preds, r2, rmse

def main():
    df = load_data()
    train, test = time_based_split(df)

    print(f"Train rows: {len(train)}  |  Test rows: {len(test)}")

    # Model 1: fundamentals only
    model1, preds1, r2_1, rmse_1 = train_and_eval(
        train, test, FUNDAMENTAL_COLS, "MODEL 1: Fundamentals only"
    )

    # Model 2: fundamentals + ESG
    model2, preds2, r2_2, rmse_2 = train_and_eval(
        train, test, FUNDAMENTAL_COLS + ESG_COLS, "MODEL 2: Fundamentals + ESG"
    )

    print("\n=== HEADLINE COMPARISON ===")
    print(f"R^2  Model 1 (no ESG): {r2_1:.4f}")
    print(f"R^2  Model 2 (+ ESG):  {r2_2:.4f}")
    delta = r2_2 - r2_1
    verdict = "ESG IMPROVED predictions" if delta > 0.01 else \
              "ESG made NO meaningful difference" if abs(delta) <= 0.01 else \
              "ESG WORSENED predictions"
    print(f"Delta: {delta:+.4f}  ->  {verdict}")

    # save test-set predictions (Model 2) for backtesting
    out = test[["ticker", "quarter", "fwd_return"]].copy()
    out["predicted_return_model2"] = preds2
    out["predicted_return_model1"] = preds1
    out.to_csv("predictions.csv", index=False)
    print("\nSaved predictions.csv for backtesting")

if __name__ == "__main__":
    main()