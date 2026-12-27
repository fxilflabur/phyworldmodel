"""Rebuild the offline results page from the locked per-case analysis."""
import argparse,json,csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"results/abc_b"
HTML=ROOT/"docs/ABC-B-review.html"
TEMPLATE=r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>断裂后的速度与动能 · Physon</title>
<style>
:root{color-scheme:light;--paper:#f4f4ef;--ink:#162e32;--dim:#496267;--rule:#cdd8d3;--teal:#096c64;--rust:#aa4025;--tile:white;--bay:#dceae5;--indigo:#4a60a3}
*{box-sizing:border-box}body{margin:0;font:15px/1.65 "Segoe UI","Microsoft YaHei",system-ui,sans-serif;background:var(--paper);color:var(--ink);font-variant-numeric:tabular-nums}main{max-width:1110px;margin:auto;padding:30px 36px 48px}header{border-bottom:1px solid var(--rule);display:flex;gap:12px;flex-wrap:wrap;justify-content:space-between;padding:0 0 16px}small,.meta,.desc{color:var(--dim);font-size:13px}.meta{letter-spacing:.08em;font-weight:600}h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,4vw,42px);line-height:1.3;letter-spacing:-.03em;margin:22px 0 10px}h2{font-size:20px;line-height:1.5;margin-bottom:9px}h3{font-size:15px}p{max-width:78ch;line-height:1.8}section{margin-top:21px;padding:24px;background:var(--tile);border:1px solid var(--rule);border-radius:14px}.row,.options{display:flex;flex-wrap:wrap;gap:8px;align-items:center}.row{justify-content:space-between;gap:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(195px,100%),1fr));gap:14px;margin-top:19px}.grid>div{min-width:0}.big{font-size:clamp(23px,3.5vw,32px);font-weight:650;letter-spacing:-.025em;line-height:1.4}.muted{color:var(--dim)}.up{color:var(--rust)}.down{color:var(--teal)}button,select{font:inherit;min-height:38px;color:var(--ink);background:var(--tile);border:1px solid var(--rule);padding:6px 14px;border-radius:8px;cursor:pointer}select{max-width:100%}button:hover{background:var(--bay)}button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:#fff}input{accent-color:var(--teal)}.bars{margin:17px 0 8px}.bar{display:grid;grid-template-columns:158px 1fr 108px;align-items:center;gap:13px;padding:6px 0}.bar b{font-weight:600;text-align:right}.track{width:100%;background:var(--paper);height:13px;border-radius:4px}.fill{height:100%;background:var(--teal);border-radius:4px}.tag{color:var(--teal);font-size:13px;font-weight:650}a{color:var(--teal);text-underline-offset:3px}.tip{background:var(--bay);font-size:14px;padding:12px 16px;border-radius:8px;margin:15px 0 0}.tables{overflow:auto;margin-top:15px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--rule)}th:first-child,td:first-child{text-align:left}th{font-weight:600;color:var(--dim)}footer{margin-top:24px;color:var(--dim);font-size:13px;line-height:1.85}label{color:var(--dim)}canvas{display:block;max-width:100%}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--indigo);outline-offset:2px}
@media(max-width:680px){main{padding:16px 12px 28px}section{padding:14px}h2{font-size:18px}.bar{grid-template-columns:1fr auto;gap:4px 8px;font-size:14px;padding:7px 0}.track{grid-column:1/-1;grid-row:2;height:9px}.bar b{grid-row:1;grid-column:2}.options{gap:6px}button,select{font-size:14px;padding:6px 10px;min-height:42px}.grid{grid-template-columns:1fr 1fr}p{font-size:14px}}
</style>
<main>
<header><span class="meta">PHYSON　/　B　·　2026.12.27</span><span class="desc">全 Transformer　·　独立确认</span></header>
<h1>断裂后，速度误差从哪里来？</h1>
<p>本轮保留原 FT2。候选改善了动能和断键识别，但两起点平均的末帧速度误差升高。下方可以切换起点，比较同一批材料上的各项干预。</p>
<section><div class="row"><strong>256 个构型 × 8 个训练种子</strong><div id="origin" class="options"></div></div>
<div id="summary" class="grid" aria-live="polite"></div>
<div class="tip" id="delta"></div></section>
<section><div class="row"><h2>真值干预与实际候选</h2><select id="metric" aria-label="比较指标"><option value="vel">末帧速度误差</option><option value="pos">末帧位置误差</option><option value="ke">动能绝对误差</option><option value="mean_vel">全窗速度误差</option></select></div>
<div class="desc">误差越小越好。蓝色为使用未来或隐藏真值的诊断，不可部署。</div>
<div id="changes" class="bars"></div>
<p class="desc">断键表同时确定了断开的连接和发生时刻。固定预测表时只替换刚度会使速度变差，换成真实断键表时同样的刚度替换会带来大幅改善。</p></section>
<section><div class="row"><h2>首断以后的局部误差</h2><select id="area" aria-label="区域评价指标"><option value="v">速度误差</option><option value="imp">净冲量误差</option><option value="cos">方向余弦</option><option value="speed">速率误差</option></select></div>
<div id="regional" class="tables"></div><p class="desc">每次间隔只包含窗口足够长的来源。近区含首断端点和一跳邻点。方向余弦跳过零速度，越接近 1 越好。早起点终点为第 51 帧，晚起点为第 64 帧。</p></section>
<footer>来源为本分支锁定的逐构型计分。重复动作和训练种子不增加独立来源数。<br><a href="ABC-B-results.md">验收报告</a>　<a href="../results/abc_b/decision.json">判定数据</a>　<a href="ABC-B-reproduction.md">复验说明</a></footer>
</main>
<script type="application/json" id="data">@@DATA</script>
<script>
const info=JSON.parse(document.getElementById('data').textContent), D=info.data
const $=id=>document.getElementById(id)
function pct(a,d=2){return (100*a).toFixed(d)+'%'}
function diff(a){return (a>0?'+':'')+pct(a)}
function cards(id,rows){$(id).innerHTML=rows.map(([name,value,style=''])=>'<div><div class="desc">'+name+'</div><div class="big '+style+'">'+value+'</div></div>').join('')}
function bars(id,rows,scale){$(id).innerHTML=rows.map(([name,val,color,text])=>'<div class="bar"><span>'+name+'</span><div class="track"><div class="fill" style="background:var(--'+color+');width:'+Math.max(0,Math.min(100,100*val/scale))+'%"></div></div><b>'+text+'</b></div>').join('')}
function options(id,rows,select,done){$(id).innerHTML='';for(const [key,label] of rows){const b=document.createElement('button');b.type='button';b.textContent=label;b.setAttribute('aria-pressed',key===select);b.onclick=()=>{for(const btn of $(id).children)btn.setAttribute('aria-pressed',btn===b);done(key)};$(id).append(b)}}
function table(id,cols,rows){$(id).innerHTML='<table><thead><tr>'+cols.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
let o="all"
const arms=[["auto","原 FT2"],["causal","候选"],["record","只记录断裂"],["100","真起始速度"],["010","真断键表"],["001","真刚度"],["110","真速度与断键表"],["101","真速度与刚度"],["011","真断键表与刚度"],["111","全部真值"]]
function update(){
 const panel=D.details[o],q=panel.compare,k=$("metric").value
 cards("summary",[["速度误差变化",diff(q.vel),q.vel>0?"up":"down"],["动能误差变化",diff(q.ke),q.ke>0?"up":"down"],["断键 F1 增量",(q.f1>=0?"+":"")+q.f1.toFixed(4)],["速度改善的来源",q.lower_cases+" / 256"]])
 $("delta").textContent="速度误差差值的 95% 配对区间 ["+q.lo.toFixed(7)+", "+q.hi.toFixed(7)+"]　·　"+q.lower_seeds+" / 8 个种子改善"
 const vals=arms.map(([arm,n])=>[n,panel.scores[arm][k],arm==="causal"?"rust":arm==="auto"?"teal":arm==="record"?"dim":"indigo",panel.scores[arm][k].toFixed(k==="ke"?8:6)])
 bars("changes",vals,Math.max(...vals.map(r=>r[1])))
 let rows=[]
 for(const origin of o==="all"?["19","32"]:[o])for(const step of [1,2,4,8,16]){
 const r=info.regional.filter(x=>x.origin===origin&&Number(x.lag)===step)
 const get=(a,b)=>r.find(x=>x.arm===a&&x.area===b)
 const val=(a,b)=>Number(get(a,b)[$("area").value]).toFixed(5)
 rows.push([origin+" → +"+step,get("auto","near").n,val("auto","near"),val("causal","near"),val("auto","far"),val("causal","far")])}
 table("regional",["起点与间隔","来源","原版近区","候选近区","原版远区","候选远区"],rows)
}
options("origin",[["all","合并"],["19","19 帧起"],["32","32 帧起"]],o,x=>{o=x;update()})
$("metric").onchange=$("area").onchange=update
update()
</script>
</html>
'''

def build():
    info={"data":json.loads((DATA/"decision.json").read_text(encoding="utf8"))}
    with (DATA.parent/"abc_b_audit/regional.csv").open(encoding="utf-8") as f:
        info["regional"]=[row for row in csv.DictReader(f) if row["arm"] in ("auto","causal")]
    raw=json.dumps(info,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    return TEMPLATE.replace("@@DATA",raw)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    html=build()
    if a.check:
        assert HTML.read_text(encoding="utf-8")==html
    else:
        with HTML.open("x",encoding="utf-8",newline="\n") as f:f.write(html)
    print("PAGE",HTML.name,len(html.encode("utf8")))
