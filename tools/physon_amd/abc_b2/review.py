"""Rebuild the offline results page from the locked per-case analysis."""
import argparse,json,csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"results/abc_b2"
HTML=ROOT/"docs/ABC-B2-review.html"
TEMPLATE=r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>传力与断裂联合训练 · Physon</title>
<style>
:root{color-scheme:light;--paper:#f4f4ef;--ink:#162e32;--dim:#496267;--rule:#cdd8d3;--teal:#096c64;--rust:#aa4025;--tile:white;--bay:#dceae5;--indigo:#4a60a3}
*{box-sizing:border-box}body{margin:0;font:15px/1.65 "Segoe UI","Microsoft YaHei",system-ui,sans-serif;background:var(--paper);color:var(--ink);font-variant-numeric:tabular-nums}main{max-width:1110px;margin:auto;padding:30px 36px 48px}header{border-bottom:1px solid var(--rule);display:flex;gap:12px;flex-wrap:wrap;justify-content:space-between;padding:0 0 16px}small,.meta,.desc{color:var(--dim);font-size:13px}.meta{letter-spacing:.08em;font-weight:600}h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,4vw,42px);line-height:1.3;letter-spacing:-.03em;margin:22px 0 10px}h2{font-size:20px;line-height:1.5;margin-bottom:9px}h3{font-size:15px}p{max-width:78ch;line-height:1.8}section{margin-top:21px;padding:24px;background:var(--tile);border:1px solid var(--rule);border-radius:14px}.row,.options{display:flex;flex-wrap:wrap;gap:8px;align-items:center}.row{justify-content:space-between;gap:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(195px,100%),1fr));gap:14px;margin-top:19px}.grid>div{min-width:0}.big{font-size:clamp(23px,3.5vw,32px);font-weight:650;letter-spacing:-.025em;line-height:1.4}.muted{color:var(--dim)}.up{color:var(--rust)}.down{color:var(--teal)}button,select{font:inherit;min-height:38px;color:var(--ink);background:var(--tile);border:1px solid var(--rule);padding:6px 14px;border-radius:8px;cursor:pointer}select{max-width:100%}button:hover{background:var(--bay)}button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:#fff}input{accent-color:var(--teal)}.bars{margin:17px 0 8px}.bar{display:grid;grid-template-columns:158px 1fr 108px;align-items:center;gap:13px;padding:6px 0}.bar b{font-weight:600;text-align:right}.track{width:100%;background:var(--paper);height:13px;border-radius:4px}.fill{height:100%;background:var(--teal);border-radius:4px}.tag{color:var(--teal);font-size:13px;font-weight:650}a{color:var(--teal);text-underline-offset:3px}.tip{background:var(--bay);font-size:14px;padding:12px 16px;border-radius:8px;margin:15px 0 0}.tables{overflow:auto;margin-top:15px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--rule)}th:first-child,td:first-child{text-align:left}th{font-weight:600;color:var(--dim)}footer{margin-top:24px;color:var(--dim);font-size:13px;line-height:1.85}label{color:var(--dim)}canvas{display:block;max-width:100%}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--indigo);outline-offset:2px}
@media(max-width:680px){main{padding:16px 12px 28px}section{padding:14px}h2{font-size:18px}.bar{grid-template-columns:1fr auto;gap:4px 8px;font-size:14px;padding:7px 0}.track{grid-column:1/-1;grid-row:2;height:9px}.bar b{grid-row:1;grid-column:2}.options{gap:6px}button,select{font-size:14px;padding:6px 10px;min-height:42px}.grid{grid-template-columns:1fr 1fr}p{font-size:14px}}
</style>
<main>
<header><span class="meta">PHYSON　/　B2　·　2026.12.27</span><span class="desc">全 Transformer　·　独立确认</span></header>
<h1>速度更准，动能与断裂却退化</h1>
<p>比较同一批材料、两种起点上的五条路径。三种新模型共享数据、初始权重和更新次数。联合训练能改善速度，单独允许梯度穿过断键判决的增益需要与截断梯度组比较。</p>
<section>
<div class="row"><div class="options" id="panel"></div><div class="options" id="origin"></div></div>
<div class="grid" id="summary" aria-live="polite"></div><div class="tip" id="ci"></div>
</section>
<section><div class="row"><h2>各路径的物理误差</h2><select id="metric" aria-label="物理误差"><option value="vel">末帧速度</option><option value="pos">末帧位置</option><option value="ke">动能绝对误差</option><option value="force">节点内力</option><option value="internal_impulse">内力冲量</option><option value="f1">断键 F1</option><option value="recall">召回率</option><option value="precision">精确率</option></select></div>
<p class="desc">F1、召回率、精确率越高越好，其余误差越低越好。</p>
<div class="bars" id="comparison"></div><div id="sub" class="desc"></div></section>
<section><div class="row"><h2>断口附近和远端</h2><select id="near" aria-label="首断后指标"><option value="v">速度误差</option><option value="imp">净冲量误差</option><option value="cos">方向余弦</option><option value="ke">动能绝对误差</option></select></div>
<div id="window" class="tables"></div><p class="desc">每个间隔按可到达该时间的独立来源计算。方向余弦排除零速点。各起点的预测长度均为 32 帧。</p></section>
<section><div class="row"><h2>独立复核 · 交换网络输出</h2><select id="swap" aria-label="交叉验证指标"><option value="vel">末帧速度误差</option><option value="ke">动能绝对误差</option><option value="f1">断键 F1</option><option value="pos">末帧位置误差</option></select></div>
<p class="desc">此处单独使用 256 个新来源。每条路径的两套 Transformer 同时读取本路径的当前状态。上方的材料组选择不改变这批样本。</p>
<div class="bars" id="second"></div><div id="swapresult" class="tip"></div></section>
<footer>来源为本分支锁定的逐构型计分。重复动作和训练种子不增加独立来源数。<br><a href="ABC-B2-results.md">验收报告</a>　<a href="../results/abc_b2/decision.json">判定数据</a>　<a href="ABC-B2-reproduction.md">复验说明</a></footer>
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
const labels=[["ft2","原 FT2"],["b1","上一轮 B"],["local","仅逐键监督"],["detach","运动损失，截断梯度"],["joint","运动损失，联合梯度"]]
let panel="test",o="all"
function draw(){
 const p=D.panels[panel][o],comp=p.contrasts.ft2,t=p.table,k=$("metric").value
 cards("summary",[["速度误差变化",diff(comp.vel),comp.vel<0?"down":"up"],["位置误差变化",diff(comp.pos),comp.pos<0?"down":"up"],["动能误差变化",diff(comp.ke),comp.ke<0?"down":"up"],["断键 F1 变化",(comp.event>=0?"+":"")+comp.event.toFixed(4)]])
 $("ci").textContent="联合梯度 vs. 原 FT2 的速度误差差值 · 95% 区间 ["+comp.lo.toFixed(7)+", "+comp.hi.toFixed(7)+"] · "+comp.lower_seeds+" / 8 个种子降低"
 const rows=labels.map(([a,n])=>[n,t[a][k],a==="joint"?"teal":a==="detach"?"indigo":"dim",t[a][k].toFixed(k==="ke"?8:6)])
 bars("comparison",rows,Math.max(...rows.map(r=>r[1])))
 const grad=p.contrasts.detach
 $("sub").textContent="联合梯度相对截断梯度，末帧速度误差 "+diff(grad.vel)+"，配对 97.5% 区间 ["+grad.corrected_lo.toFixed(8)+", "+grad.corrected_hi.toFixed(8)+"]。"
 const parts=[]
 for(const g of o==="all"?["19","32"]:[o]){
 const z=D.panels[panel][g].table
 for(const f of [1,2,4,8,16]){
 let cell=(a,b)=>z[a].regions[f][b][$("near").value].toFixed(6)
 parts.push([g+" 起 +"+f,z.joint.regions[f].near.count,cell("ft2","near"),cell("joint","near"),cell("ft2","far"),cell("joint","far")])
 }}
 table("window",["起点与间隔","来源数","原版近区","联合近区","原版远端","联合远端"],parts)
 const extra=info.extra.panels[o],sn=$("swap").value,s=extra.table
 const vals=[["v00","原刚度 · 原事件"],["v10","新刚度 · 原事件"],["v01","原刚度 · 新事件"],["v11","新刚度 · 新事件"]].map(([key,label])=>[label,s[key][sn],key==="v10"?"teal":key==="v11"?"indigo":"dim",s[key][sn].toFixed(sn==="ke"?8:6)])
 bars("second",vals,Math.max(...vals.map(r=>r[1])))
 $("swapresult").textContent="仅替换刚度后，速度误差 "+diff(s.v10.vel/s.v00.vel-1)+"，动能误差 "+diff(s.v10.ke/s.v00.ke-1)+"，断键 F1 变化 "+(s.v10.f1-s.v00.f1).toFixed(5)+"。"
}
options("panel",[["test","同分布 · 256"],["place","强异质性 · 128"]],panel,v=>{panel=v;draw()})
options("origin",[["all","合并"],["19","第 19 帧起"],["32","第 32 帧起"]],o,v=>{o=v;draw()})
for(const id of ["near","metric","swap"])$(id).onchange=draw
draw()
</script>
</html>
'''

def build():
    info={"data":json.loads((DATA/"decision.json").read_text(encoding="utf8"))}
    info["extra"]=json.loads((DATA.parent/"abc_b2r/decision.json").read_text(encoding="utf-8"))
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
