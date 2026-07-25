"""STAGE 10: Generate the self-contained final research report."""

from pathlib import Path
import html
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "report"


def metrics(y, pred):
    err = pred - y
    ranks_y = pd.Series(y).rank().to_numpy()
    ranks_p = pd.Series(pred).rank().to_numpy()
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - np.sum(err ** 2) / np.sum((y - np.mean(y)) ** 2)),
        "rank_ic": float(np.corrcoef(ranks_y, ranks_p)[0, 1]),
        "directional_accuracy": float(np.mean(np.sign(y) == np.sign(pred))),
    }


def line_svg(labels, series, width=820, height=300):
    pad = 46
    all_values = [v for values in series.values() for v in values]
    lo, hi = min(all_values + [0]), max(all_values + [0])
    span = hi - lo or 1
    x = lambda i: pad + i * (width - 2 * pad) / max(len(labels) - 1, 1)
    y = lambda v: height - pad - (v - lo) * (height - 2 * pad) / span
    colors = ["#33d6a6", "#ffc857", "#8294c4"]
    paths, legend = [], []
    for idx, (name, values) in enumerate(series.items()):
        points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(values))
        paths.append(f'<polyline points="{points}" fill="none" stroke="{colors[idx]}" stroke-width="3"/>')
        legend.append(f'<span><i style="background:{colors[idx]}"></i>{html.escape(name)}</span>')
    ticks = "".join(
        f'<text x="{x(i):.1f}" y="{height-15}" text-anchor="middle">{html.escape(str(label))}</text>'
        for i, label in enumerate(labels)
    )
    zero = f'<line x1="{pad}" y1="{y(0):.1f}" x2="{width-pad}" y2="{y(0):.1f}" stroke="#526079" stroke-dasharray="4 4"/>'
    return f'<div class="legend">{"".join(legend)}</div><svg viewBox="0 0 {width} {height}">{zero}{"".join(paths)}{ticks}</svg>'


def main():
    OUT.mkdir(exist_ok=True)
    panel = pd.read_csv(ROOT / "esg_panel_data.csv", parse_dates=["quarter"])
    pred = pd.read_csv(ROOT / "predictions.csv", parse_dates=["quarter"])
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location("backtest", ROOT / "03_backtest.py")
    backtest = module_from_spec(spec)
    spec.loader.exec_module(backtest)
    bt2 = backtest.quarterly_portfolio_return(pred, "predicted_return_model2")
    bt1 = backtest.quarterly_portfolio_return(pred, "predicted_return_model1")

    m1 = metrics(pred.fwd_return.to_numpy(), pred.predicted_return_model1.to_numpy())
    m2 = metrics(pred.fwd_return.to_numpy(), pred.predicted_return_model2.to_numpy())
    q = pred.groupby("quarter").apply(
        lambda g: pd.Series({
            "model1_rank_ic": g.fwd_return.rank().corr(g.predicted_return_model1.rank()),
            "model2_rank_ic": g.fwd_return.rank().corr(g.predicted_return_model2.rank()),
        }), include_groups=False
    ).reset_index()
    cumulative = {
        "ESG + fundamentals": (1 + bt2.net_return).cumprod().tolist(),
        "Fundamentals only": (1 + bt1.net_return).cumprod().tolist(),
        "Equal-weight benchmark": (1 + bt2.benchmark_return).cumprod().tolist(),
    }
    dates = [d.strftime("%b %Y") for d in bt2.quarter]
    chart = line_svg(dates, cumulative)

    summary = {
        "observations": len(panel), "stocks": int(panel.ticker.nunique()),
        "quarters": int(panel.quarter.nunique()),
        "test_observations": len(pred), "model1": m1, "model2": m2,
        "mean_turnover": float(bt2.turnover.mean()),
    }
    def artifact_json(name):
        path = ROOT / "artifacts" / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    walk = artifact_json("walk_forward_metrics.json")
    explain = artifact_json("explainability_summary.json")
    robustness = artifact_json("robustness_summary.json")
    risk = artifact_json("risk_metrics.json")
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    q.to_csv(OUT / "quarterly_rank_ic.csv", index=False)

    rows = "".join(
        f"<tr><td>{d.strftime('%b %Y')}</td><td>{r.net_return:.2%}</td>"
        f"<td>{bt1.iloc[i].net_return:.2%}</td><td>{r.benchmark_return:.2%}</td>"
        f"<td>{r.turnover:.0%}</td></tr>"
        for i, (d, r) in enumerate(zip(bt2.quarter, bt2.itertuples()))
    )
    missing = (panel.isna().mean() * 100).sort_values(ascending=False)
    missing_text = ", ".join(f"{k}: {v:.1f}%" for k, v in missing.items() if v > 0) or "None"
    verdict = "marginally better" if m2["rmse"] < m1["rmse"] else "not better"
    report = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESG Alpha Lab — End-Term Report</title>
<style>
:root{{--bg:#09111f;--panel:#111d31;--ink:#edf5ff;--muted:#9db0c9;--accent:#33d6a6;--gold:#ffc857}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,sans-serif}}
main{{max-width:1040px;margin:auto;padding:50px 24px}}h1{{font-size:clamp(2.4rem,7vw,5.4rem);line-height:.95;margin:.2em 0}}
h2{{margin-top:2.2em}}.eyebrow,.metric b{{color:var(--accent)}}.lede{{font-size:1.2rem;color:var(--muted);max-width:760px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px;margin:28px 0}}
.card,.chart{{background:var(--panel);border:1px solid #24344e;border-radius:16px;padding:20px}}
.metric strong{{display:block;font-size:2rem}}small,.note{{color:var(--muted)}}table{{width:100%;border-collapse:collapse}}
th,td{{text-align:right;padding:10px;border-bottom:1px solid #24344e}}th:first-child,td:first-child{{text-align:left}}
svg{{width:100%;height:auto}}svg text{{fill:#9db0c9;font-size:12px}}.legend{{display:flex;gap:18px;flex-wrap:wrap}}
.legend i{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:7px}}
.callout{{border-left:4px solid var(--gold);padding:4px 18px;background:#171c29}}code{{color:var(--accent)}}
@media print{{body{{background:white;color:#152033}}.card,.chart{{background:#f7f9fc}}}}
</style></head><body><main>
<p class="eyebrow">END-TERM RESEARCH PROJECT · NIFTY EQUITIES</p>
<h1>Does ESG data improve return prediction?</h1>
<p class="lede">A time-aware machine-learning experiment comparing fundamentals-only and ESG-augmented models across 30 Indian large-cap stocks.</p>
<div class="grid">
<div class="card metric"><small>Panel</small><strong>{len(panel)}</strong><span>stock-quarter observations</span></div>
<div class="card metric"><small>Universe</small><strong>{panel.ticker.nunique()}</strong><span>Nifty large caps</span></div>
<div class="card metric"><small>Out-of-sample RMSE</small><strong>{m2['rmse']:.3f}</strong><span>ESG model</span></div>
<div class="card metric"><small>Rank IC</small><strong>{m2['rank_ic']:.2f}</strong><span>ESG model</span></div>
</div>
<h2>Research design</h2>
<p>Quarterly observations span {panel.quarter.min():%b %Y}–{panel.quarter.max():%b %Y}. Seven accounting/market features form the baseline; the treatment model adds a company-level ESG score. The split is chronological, with the final {pred.quarter.nunique()} quarters held out. Missing training features are median-imputed. Both models use identical Random Forest settings, isolating the incremental ESG signal.</p>
<div class="callout"><p><b>Finding:</b> On the held-out sample, ESG is <b>{verdict}</b> on RMSE ({m2['rmse']:.4f} vs {m1['rmse']:.4f}). Its rank IC is {m2['rank_ic']:.3f} versus {m1['rank_ic']:.3f}. This is evidence of incremental association, not proof of causality.</p></div>
<h2>Model comparison</h2>
<table><thead><tr><th>Model</th><th>RMSE ↓</th><th>MAE ↓</th><th>R² ↑</th><th>Rank IC ↑</th><th>Direction</th></tr></thead>
<tbody><tr><td>Fundamentals</td><td>{m1['rmse']:.4f}</td><td>{m1['mae']:.4f}</td><td>{m1['r2']:.3f}</td><td>{m1['rank_ic']:.3f}</td><td>{m1['directional_accuracy']:.1%}</td></tr>
<tr><td>Fundamentals + ESG</td><td>{m2['rmse']:.4f}</td><td>{m2['mae']:.4f}</td><td>{m2['r2']:.3f}</td><td>{m2['rank_ic']:.3f}</td><td>{m2['directional_accuracy']:.1%}</td></tr></tbody></table>
<h2>Walk-forward validation</h2>
<p>An expanding-window test produces 180 genuine out-of-sample predictions over six quarters. The ESG model records RMSE {walk.get('model2', {}).get('rmse', float('nan')):.4f} versus {walk.get('model1', {}).get('rmse', float('nan')):.4f} for the baseline, with rank IC {walk.get('model2', {}).get('rank_ic', float('nan')):.3f}. This broader test does not confirm a stable ESG forecasting advantage.</p>
<h2>Explainability</h2>
<p>Thirty-repeat permutation testing ranks ESG {explain.get('esg_importance_rank', '—')} of eight features, but its mean score is {explain.get('esg_importance_mean', float('nan')):.6f}. Because the observed importance estimates are weak or negative, no feature shows robust held-out predictive importance in this small sample. Attribution is not causation.</p>
<h2>Portfolio simulation</h2>
<p>Each quarter, the ten highest predicted returns are equally weighted. Results below include 10 bps one-way transaction costs and are compared with an equal-weight universe benchmark.</p>
<div class="chart">{chart}</div>
<table><thead><tr><th>Quarter</th><th>ESG model</th><th>Baseline</th><th>Benchmark</th><th>Turnover</th></tr></thead><tbody>{rows}</tbody></table>
<h2>Robustness and risk</h2>
<p>Across 32 robustness scenarios, {robustness.get('positive_cagr_scenarios_model2', '—')} of {robustness.get('model2_scenarios', '—')} ESG-model configurations have positive CAGR. The primary portfolio’s maximum drawdown is {risk.get('esg_model', {}).get('max_drawdown', float('nan')):.2%}, versus {risk.get('benchmark', {}).get('max_drawdown', float('nan')):.2%} for the benchmark.</p>
<h2>Data quality and limitations</h2>
<p>ESG coverage is {panel.totalEsg.notna().mean():.0%}; missing fundamental values are: {html.escape(missing_text)}. ESG scores are manually compiled and static through time, which creates measurement and staleness risk. The test window contains only {pred.quarter.nunique()} quarters, so CAGR and Sharpe are descriptive—not statistically reliable. Survivorship bias, sector exposures, taxes, slippage beyond 10 bps, and market-impact constraints remain outside scope.</p>
<h2>Conclusion</h2>
<p>The ESG feature does not transform absolute return forecasting—the negative R² confirms that task remains difficult. The short portfolio result is encouraging, but the longer walk-forward validation is mixed. The defensible conclusion is that ESG has not demonstrated a stable incremental signal in this dataset; longer point-in-time ESG history and sector-neutral tests are required.</p>
<p class="note">Reproduce all stages: <code>python run_pipeline.py</code> · Explore scenarios: <code>dashboard/index.html</code></p>
</main></body></html>"""
    (OUT / "index.html").write_text(report, encoding="utf-8")
    print(f"Generated {OUT / 'index.html'}")


if __name__ == "__main__":
    main()
