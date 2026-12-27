"""Rebuild the offline results page from the locked per-case analysis."""
import argparse,json,csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"results/abc_c2"
HTML=ROOT/"docs/ABC-C2-review.html"
TEMPLATE=r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>陌生材料律与跨结构迁移 · Physon</title>
<style>
:root{color-scheme:light;--paper:#f4f4ef;--ink:#162e32;--dim:#496267;--rule:#cdd8d3;--teal:#096c64;--rust:#aa4025;--tile:white;--bay:#dceae5;--indigo:#4a60a3}
*{box-sizing:border-box}body{margin:0;font:15px/1.65 "Segoe UI","Microsoft YaHei",system-ui,sans-serif;background:var(--paper);color:var(--ink);font-variant-numeric:tabular-nums}main{max-width:1110px;margin:auto;padding:30px 36px 48px}header{border-bottom:1px solid var(--rule);display:flex;gap:12px;flex-wrap:wrap;justify-content:space-between;padding:0 0 16px}small,.meta,.desc{color:var(--dim);font-size:13px}.meta{letter-spacing:.08em;font-weight:600}h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,4vw,42px);line-height:1.3;letter-spacing:-.03em;margin:22px 0 10px}h2{font-size:20px;line-height:1.5;margin-bottom:9px}h3{font-size:15px}p{max-width:78ch;line-height:1.8}section{margin-top:21px;padding:24px;background:var(--tile);border:1px solid var(--rule);border-radius:14px}.row,.options{display:flex;flex-wrap:wrap;gap:8px;align-items:center}.row{justify-content:space-between;gap:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(195px,100%),1fr));gap:14px;margin-top:19px}.grid>div{min-width:0}.big{font-size:clamp(23px,3.5vw,32px);font-weight:650;letter-spacing:-.025em;line-height:1.4}.muted{color:var(--dim)}.up{color:var(--rust)}.down{color:var(--teal)}button,select{font:inherit;min-height:38px;color:var(--ink);background:var(--tile);border:1px solid var(--rule);padding:6px 14px;border-radius:8px;cursor:pointer}select{max-width:100%}button:hover{background:var(--bay)}button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:#fff}input{accent-color:var(--teal)}.bars{margin:17px 0 8px}.bar{display:grid;grid-template-columns:158px 1fr 108px;align-items:center;gap:13px;padding:6px 0}.bar b{font-weight:600;text-align:right}.track{width:100%;background:var(--paper);height:13px;border-radius:4px}.fill{height:100%;background:var(--teal);border-radius:4px}.tag{color:var(--teal);font-size:13px;font-weight:650}a{color:var(--teal);text-underline-offset:3px}.tip{background:var(--bay);font-size:14px;padding:12px 16px;border-radius:8px;margin:15px 0 0}.tables{overflow:auto;margin-top:15px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--rule)}th:first-child,td:first-child{text-align:left}th{font-weight:600;color:var(--dim)}footer{margin-top:24px;color:var(--dim);font-size:13px;line-height:1.85}label{color:var(--dim)}canvas{display:block;max-width:100%}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--indigo);outline-offset:2px}
@media(max-width:680px){main{padding:16px 12px 28px}section{padding:14px}h2{font-size:18px}.bar{grid-template-columns:1fr auto;gap:4px 8px;font-size:14px;padding:7px 0}.track{grid-column:1/-1;grid-row:2;height:9px}.bar b{grid-row:1;grid-column:2}.options{gap:6px}button,select{font-size:14px;padding:6px 10px;min-height:42px}.grid{grid-template-columns:1fr 1fr}p{font-size:14px}}
</style>
<main>
<header><span class="meta">PHYSON　/　C2　·　2026.12.27</span><span class="desc">全 Transformer　·　独立确认</span></header>
<h1>换一种材料规律，首断时间还准吗？</h1>
<p>首轮让全 Transformer 从局部应变与两路反力推断受力响应。复核用另一批来源，比较同一份反力在归一化前后的效果。各轮只在自己的同一面板中比较。</p>
<section><div id="study" class="options"></div>
<div class="row" style="margin-top:16px"><label for="cohort">物理基准</label><select id="cohort"></select></div>
<div id="cards" class="grid"></div>
<div class="tip" id="claim" aria-live="polite"></div></section>
<section><div class="row"><h2>不同信息与预测方式</h2><select id="metric" aria-label="指标"><option value="life">首断时间绝对误差</option><option value="force">反力曲线误差</option><option value="brier">断裂概率误差</option><option value="pos">末帧位置误差</option><option value="vel">末帧速度误差</option><option value="f1">断键 F1</option><option value="local_rank">同命令配对准确率</option></select></div>
<p class="desc">首断时间按整个探测窗口归一，未断裂时记为观察截止。时间、反力、概率、位置与速度误差越小越好。F1 和准确率越高越好。</p>
<div id="bands" class="bars"></div><div class="desc" id="compare"></div></section>
<section><h2>分材料律结果</h2>
<p class="desc">同一行是同一套仿真机制。显示该组的平均首断时间误差，不能将虚拟材料视为独立实物。</p><div class="tables" id="laws"></div></section>
<section><h2>对参考时间步的敏感度</h2><div class="tables" id="stability"></div>
<p class="desc">顺序变化含平局的变化。复核增加了更细步长的参考，学生预测保持原来 256 步不变。时间变化用窗口比例表示。</p></section>
<footer>来源为本分支锁定的逐构型计分。重复动作和训练种子不增加独立来源数。<br><a href="ABC-C2-results.md">验收报告</a>　<a href="../results/abc_c2/decision.json">判定数据</a>　<a href="ABC-C2-reproduction.md">复验说明</a></footer>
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
const original=[["sensor","反力与局部应变"],["history","只给局部应变"],["swap","反力置换"],["peak","仅峰值"],["command","仅命令"],["legacy","上轮 C"],["variation","标定总变差"],["cubic","立方律"],["elastic","无退化"]]
const second=[["norm","归一化反力"],["raw","原始反力"],["blind","无反力"],["swap","置换反力"],["variation","标定总变差"]]
let r=false
function choose(){
 let sets=r?[["test","新规律 III/IV · 8×8 · 256 块"],["place","新规律 III/IV · 12×8 · 256 块"],["width","复测规律 I/II · 8×8 · 128 块"],["both","复测规律 I/II · 12×8 · 128 块"]]:[["width","新规律 I/II · 8×8 · 256 块"],["both","新规律 I/II · 12×8 · 256 块"],["test","训练规律 · 8×8 · 128 块"],["place","训练规律 · 12×8 · 128 块"]]
 $("cohort").replaceChildren(...sets.map(([v,text])=>new Option(text,v)));draw()
}
function draw(){
 const d=r?info.extra:D,key=$("cohort").value,p=d.panels[key],a=r?"norm":"sensor",ctrl=r?"raw":d.selected,metric=$("metric").value
 const names=r?second:original
 const title=k=>names.find(([n])=>k===n)[1]
 const digits=metric==="local_rank"?pct:x=>x.toFixed(5)
 cards("cards",[[title(a),p.table[a].life.toFixed(5)],[title(ctrl),p.table[ctrl].life.toFixed(5)],["首断时间误差变化",diff(p.main.relative),p.main.relative<0?"down":"up"],["改善的训练种子",p.main.lower_seeds+" / 8"]])
 const state=d.checks[key]
 $("claim").textContent=(state?(Object.values(state).every(Boolean)?"本面板通过联合判据":"本面板未通过联合判据"):"描述性分组")+" · 首断误差差值 97.5% 区间 ["+p.main.corrected_lo.toFixed(6)+", "+p.main.corrected_hi.toFixed(6)+"]。"
 const rows=names.map(([k,n])=>[n,p.table[k][metric],k===a?"teal":k===ctrl?"indigo":"dim",digits(p.table[k][metric])])
 bars("bands",rows,metric==="local_rank"||metric==="f1"?1:Math.max(...rows.map(z=>z[1])))
 $("compare").textContent="同命令配对中可判先后的比例 "+pct(p.table[a].local_valid)+"。预测平局按半分计算。"
 const families=Object.values(p.family)
 const labels=families.length===4?["二次","四次","持续时间","阈值激活"]:r&&["test","place"].includes(key)?["III · 饱和疲劳","IV · 激活与时间"]:["I · 混合幅值","II · 历史耦合"]
 table("laws",["机制",title(a),r?"原始反力":"仅应变","总变差","相对总变差"],families.map((t,i)=>[labels[i],t[a].life.toFixed(5),t[r?"raw":"history"].life.toFixed(5),t.variation.life.toFixed(5),diff(t[a].life/t.variation.life-1)]))
 const ref=Object.entries(p.refinement)
 table("stability",["参考步数","是否断裂变化","局部顺序变化","时间变化",...(r?["相对原始反力"]:[])],ref.map(([k,q])=>[k,q.flips+" / "+6*q.n,q.orders+" / "+q.n,q.time.toFixed(5),...(r?[diff(p.paired_resolution[k].raw.candidate/p.paired_resolution[k].raw.reference-1)]:[])]))
}
options("study",[["first","首轮 C2"],["audit","独立复核 C2R"]],"first",v=>{r=v==="audit";choose()})
$("cohort").onchange=$("metric").onchange=draw;choose()
</script>
</html>
'''

def build():
    info={"data":json.loads((DATA/"decision.json").read_text(encoding="utf8"))}
    info["extra"]=json.loads((DATA.parent/"abc_c2r/decision.json").read_text(encoding="utf-8"))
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
