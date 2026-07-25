"""Run the complete checked-in analysis without refetching remote data."""

from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

STAGES = [
    "02_train_models.py", "03_backtest.py", "04_eda.py",
    "05_validate_models.py", "06_explainability.py",
    "07_portfolio_robustness.py", "08_risk_attribution.py",
    "09_dashboard.py", "10_generate_report.py",
]

for stage in STAGES:
    print(f"\n{'=' * 72}\nRUNNING {stage}\n{'=' * 72}")
    runpy.run_path(str(ROOT / stage), run_name="__main__")

print("\nPipeline complete. Open report/index.html and dashboard/index.html.")
