"""STAGE 5: Expanding-window walk-forward validation."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from esg_utils import ARTIFACTS, FUNDAMENTALS, ESG_FEATURES, read_panel, regression_metrics, write_json


def fit_predict(train, test, columns):
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=300, max_depth=5, min_samples_leaf=3,
                              random_state=42, n_jobs=-1),
    )
    model.fit(train[columns], train.fwd_return)
    return model, model.predict(test[columns])


def main(min_train_quarters=6):
    df = read_panel()
    quarters = sorted(df.quarter.unique())
    outputs = []
    for idx in range(min_train_quarters, len(quarters)):
        test_q = quarters[idx]
        train, test = df[df.quarter < test_q], df[df.quarter == test_q].copy()
        _, test["predicted_return_model1"] = fit_predict(train, test, FUNDAMENTALS)
        _, test["predicted_return_model2"] = fit_predict(train, test, ESG_FEATURES)
        test["train_quarters"] = idx
        outputs.append(test[["ticker", "quarter", "fwd_return", "predicted_return_model1",
                             "predicted_return_model2", "train_quarters"]])
    predictions = pd.concat(outputs, ignore_index=True)
    predictions.to_csv(ARTIFACTS / "walk_forward_predictions.csv", index=False)

    per_quarter = []
    for quarter, group in predictions.groupby("quarter"):
        row = {"quarter": quarter}
        for label in ("model1", "model2"):
            row.update({f"{label}_{k}": v for k, v in regression_metrics(
                group.fwd_return, group[f"predicted_return_{label}"]).items()})
        per_quarter.append(row)
    pd.DataFrame(per_quarter).to_csv(ARTIFACTS / "walk_forward_by_quarter.csv", index=False)
    overall = {
        label: regression_metrics(predictions.fwd_return, predictions[f"predicted_return_{label}"])
        for label in ("model1", "model2")
    }
    write_json("walk_forward_metrics.json", overall)
    print(f"Stage 5 complete: {len(predictions)} genuine out-of-sample predictions across {len(outputs)} quarters")


if __name__ == "__main__":
    main()
