"""STAGE 9: Generate a standalone interactive scenario dashboard."""

from pathlib import Path
import json
from esg_utils import ROOT, read_predictions


def main():
    out = ROOT / "dashboard"
    out.mkdir(exist_ok=True)
    df = read_predictions()
    records = [{
        "ticker": r.ticker.replace(".NS", ""), "quarter": r.quarter.strftime("%Y-%m-%d"),
        "actual": round(r.fwd_return, 7), "m1": round(r.predicted_return_model1, 7),
        "m2": round(r.predicted_return_model2, 7),
    } for r in df.itertuples()]
    template = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESG Alpha Lab — Scenario Dashboard</title><style>
:root{--bg:#07111f;--card:#101e32;--ink:#edf7ff;--muted:#9fb2c9;--a:#2bd7a3;--b:#ffca58}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px system-ui}main{max-width:1100px;margin:auto;padding:35px 20px}
h1{font-size:clamp(2rem,6vw,4.5rem);margin:.15em 0}.sub{color:var(--muted);font-size:1.1rem}
.controls,.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:24px 0}
label,.card{background:var(--card);padding:16px;border-radius:14px;border:1px solid #243650}select,input{width:100%;margin-top:8px}
.card b{font-size:1.8rem;display:block;color:var(--a)}svg{width:100%;background:var(--card);border-radius:14px}
table{width:100%;border-collapse:collapse;margin-top:20px}th,td{text-align:right;padding:9px;border-bottom:1px solid #243650}th:first-child,td:first-child{text-align:left}
</style></head><body><main><small>STAGE 9 · INTERACTIVE RESEARCH TOOL</small><h1>Portfolio scenario lab</h1>
<p class="sub">Change the model, portfolio size, and transaction cost. Calculations update locally in your browser.</p>
<div class="controls"><label>Ranking model<select id="model"><option value="m2">Fundamentals + ESG</option><option value="m1">Fundamentals only</option></select></label>
<label>Portfolio size<input id="n" type="range" min="5" max="20" step="5" value="10"><output id="nout">10 stocks</output></label>
<label>Cost per rebalance<select id="cost"><option value="0">0 bps</option><option value="10" selected>10 bps</option><option value="25">25 bps</option><option value="50">50 bps</option></select></label></div>
<div class="cards"><div class="card">Total return<b id="total">—</b></div><div class="card">Annualized return<b id="cagr">—</b></div><div class="card">Sharpe ratio<b id="sharpe">—</b></div><div class="card">Average turnover<b id="turnover">—</b></div></div>
<svg id="chart" viewBox="0 0 900 300"></svg><table><thead><tr><th>Quarter</th><th>Net return</th><th>Benchmark</th><th>Turnover</th><th>Holdings</th></tr></thead><tbody id="rows"></tbody></table>
<script>const DATA=__DATA__;const $=x=>document.getElementById(x),pct=x=>(100*x).toFixed(2)+'%';
function calc(){const model=$('model').value,n=+$('n').value,cost=+$('cost').value;$('nout').textContent=n+' stocks';
let prev=new Set(),wealth=1,bw=1,rets=[],turns=[],rows=[];const qs=[...new Set(DATA.map(x=>x.quarter))];
for(const q of qs){let g=DATA.filter(x=>x.quarter===q).sort((a,b)=>b[model]-a[model]),pick=g.slice(0,n),now=new Set(pick.map(x=>x.ticker));
let turn=prev.size?[...now].filter(x=>!prev.has(x)).length/n:1,gross=pick.reduce((s,x)=>s+x.actual,0)/n,net=gross-turn*cost/10000,bench=g.reduce((s,x)=>s+x.actual,0)/g.length;
wealth*=1+net;bw*=1+bench;rets.push(net);turns.push(turn);rows.push({q,net,bench,turn,names:[...now].join(', '),wealth,bw});prev=now}
let mean=rets.reduce((a,b)=>a+b,0)/rets.length,sd=Math.sqrt(rets.reduce((s,x)=>s+(x-mean)**2,0)/(rets.length-1));
$('total').textContent=pct(wealth-1);$('cagr').textContent=pct(wealth**(4/rets.length)-1);$('sharpe').textContent=(mean/sd*2).toFixed(2);$('turnover').textContent=pct(turns.reduce((a,b)=>a+b,0)/turns.length);
$('rows').innerHTML=rows.map(r=>`<tr><td>${r.q}</td><td>${pct(r.net)}</td><td>${pct(r.bench)}</td><td>${pct(r.turn)}</td><td>${r.names}</td></tr>`).join('');
let vals=rows.flatMap(r=>[r.wealth,r.bw]),lo=Math.min(...vals,.9),hi=Math.max(...vals,1.1),X=i=>50+i*800/(rows.length-1),Y=v=>260-(v-lo)*220/(hi-lo);
let path=k=>rows.map((r,i)=>(i?'L':'M')+X(i)+' '+Y(r[k])).join(' ');$('chart').innerHTML=`<path d="${path('wealth')}" fill="none" stroke="#2bd7a3" stroke-width="4"/><path d="${path('bw')}" fill="none" stroke="#ffca58" stroke-width="3"/><text x="55" y="30" fill="#2bd7a3">Portfolio</text><text x="150" y="30" fill="#ffca58">Benchmark</text>`}
['model','n','cost'].forEach(x=>$(x).addEventListener('input',calc));calc();</script></main></body></html>"""
    (out / "index.html").write_text(template.replace("__DATA__", json.dumps(records)), encoding="utf-8")
    print(f"Stage 9 complete: {out / 'index.html'}")


if __name__ == "__main__":
    main()
