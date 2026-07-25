"""STAGE 6: Out-of-sample permutation importance and ESG response profile."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import make_pipeline
from esg_utils import ARTIFACTS, ESG_FEATURES, read_panel, write_json


def main():
    df = read_panel()
    quarters = sorted(df.quarter.unique())
    test_quarters = quarters[-3:]
    train, test = df[~df.quarter.isin(test_quarters)], df[df.quarter.isin(test_quarters)]
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=500, max_depth=5, min_samples_leaf=3,
                              random_state=42, n_jobs=-1),
    )
    model.fit(train[ESG_FEATURES], train.fwd_return)
    result = permutation_importance(
        model, test[ESG_FEATURES], test.fwd_return, scoring="neg_mean_squared_error",
        n_repeats=30, random_state=42, n_jobs=1,
    )
    importance = pd.DataFrame({
        "feature": ESG_FEATURES, "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False)
    importance.to_csv(ARTIFACTS / "permutation_importance.csv", index=False)

    reference = test[ESG_FEATURES].copy()
    grid = np.linspace(df.totalEsg.quantile(.05), df.totalEsg.quantile(.95), 15)
    profile = []
    for score in grid:
        scenario = reference.copy()
        scenario["totalEsg"] = score
        profile.append({"esg_score": score, "mean_predicted_return": model.predict(scenario).mean()})
    pd.DataFrame(profile).to_csv(ARTIFACTS / "esg_response_profile.csv", index=False)
    esg_row = importance[importance.feature == "totalEsg"].iloc[0]
    write_json("explainability_summary.json", {
        "test_quarters": len(test_quarters), "permutation_repeats": 30,
        "esg_importance_mean": esg_row.importance_mean,
        "esg_importance_rank": int(importance.reset_index(drop=True).index[importance.feature.eq("totalEsg")][0] + 1),
        "warning": "Permutation importance is predictive attribution, not causal ESG impact.",
    })
    print("Stage 6 complete: permutation importance and ESG response profile saved")


if __name__ == "__main__":
    main()
