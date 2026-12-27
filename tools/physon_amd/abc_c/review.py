"""Rebuild the offline results page from the locked per-case analysis."""
import argparse,json,csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"results/abc_c"
HTML=ROOT/"docs/ABC-C-review.html"
TEMPLATE=r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>循环疲劳与局部历史 · Physon</title>
<style>
:root{color-scheme:light;--paper:#f4f4ef;--ink:#162e32;--dim:#496267;--rule:#cdd8d3;--teal:#096c64;--rust:#aa4025;--tile:white;--bay:#dceae5;--indigo:#4a60a3}
*{box-sizing:border-box}body{margin:0;font:15px/1.65 "Segoe UI","Microsoft YaHei",system-ui,sans-serif;background:var(--paper);color:var(--ink);font-variant-numeric:tabular-nums}main{max-width:1110px;margin:auto;padding:30px 36px 48px}header{border-bottom:1px solid var(--rule);display:flex;gap:12px;flex-wrap:wrap;justify-content:space-between;padding:0 0 16px}small,.meta,.desc{color:var(--dim);font-size:13px}.meta{letter-spacing:.08em;font-weight:600}h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,4vw,42px);line-height:1.3;letter-spacing:-.03em;margin:22px 0 10px}h2{font-size:20px;line-height:1.5;margin-bottom:9px}h3{font-size:15px}p{max-width:78ch;line-height:1.8}section{margin-top:21px;padding:24px;background:var(--tile);border:1px solid var(--rule);border-radius:14px}.row,.options{display:flex;flex-wrap:wrap;gap:8px;align-items:center}.row{justify-content:space-between;gap:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(195px,100%),1fr));gap:14px;margin-top:19px}.grid>div{min-width:0}.big{font-size:clamp(23px,3.5vw,32px);font-weight:650;letter-spacing:-.025em;line-height:1.4}.muted{color:var(--dim)}.up{color:var(--rust)}.down{color:var(--teal)}button,select{font:inherit;min-height:38px;color:var(--ink);background:var(--tile);border:1px solid var(--rule);padding:6px 14px;border-radius:8px;cursor:pointer}select{max-width:100%}button:hover{background:var(--bay)}button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:#fff}input{accent-color:var(--teal)}.bars{margin:17px 0 8px}.bar{display:grid;grid-template-columns:158px 1fr 108px;align-items:center;gap:13px;padding:6px 0}.bar b{font-weight:600;text-align:right}.track{width:100%;background:var(--paper);height:13px;border-radius:4px}.fill{height:100%;background:var(--teal);border-radius:4px}.tag{color:var(--teal);font-size:13px;font-weight:650}a{color:var(--teal);text-underline-offset:3px}.tip{background:var(--bay);font-size:14px;padding:12px 16px;border-radius:8px;margin:15px 0 0}.tables{overflow:auto;margin-top:15px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--rule)}th:first-child,td:first-child{text-align:left}th{font-weight:600;color:var(--dim)}footer{margin-top:24px;color:var(--dim);font-size:13px;line-height:1.85}label{color:var(--dim)}canvas{display:block;max-width:100%}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--indigo);outline-offset:2px}
@media(max-width:680px){main{padding:16px 12px 28px}section{padding:14px}h2{font-size:18px}.bar{grid-template-columns:1fr auto;gap:4px 8px;font-size:14px;padding:7px 0}.track{grid-column:1/-1;grid-row:2;height:9px}.bar b{grid-row:1;grid-column:2}.options{gap:6px}button,select{font-size:14px;padding:6px 10px;min-height:42px}.grid{grid-template-columns:1fr 1fr}p{font-size:14px}}
</style>
<main>
<header><span class="meta">PHYSON　/　C　·　2026.12.27</span><span class="desc">全 Transformer　·　独立确认</span></header>
<h1>相同终态，哪块板会先断？</h1>
<p>比较同一块带缺口材料的不同加载经历。两块板在探测前都已卸载、静止，连接图相同。每组换用同样的再加载动作，回答谁先发生新断裂。</p>
<section>
<div class="row"><h2>不同条件下的首断排序</h2><span id="cohort" class="tag"></span></div>
<div id="which" class="options"></div><div id="cards" class="grid" aria-live="polite"></div>
<div id="ranks" class="bars"></div><p class="desc">正确为 1，预测平局为 0.5。真值平局不计入排序。蓝色为只读取可见应变的解析对照，绿色为学习到的累计状态。</p>
<div class="tip" id="detail"></div></section>
<section><h2>实际推演的误差</h2>
<p class="desc">来自首轮独立确认的 256 个新来源，按六种预处理、四种材料机制汇总。概率误差采用固定时点评分，越小越好。</p><div id="body" class="tables"></div></section>
<section><h2>把相同的加载循环调换顺序</h2><p>参考模型的累计量与先后顺序无关。若模型对调换后的同一组循环给出不同首断时刻，说明它仍在使用不应改变结果的顺序信息。</p><div id="shift" class="bars"></div><p class="desc">严格补验的首断时刻变化率。零代表通过这项等价检查。比例来自原始 256 子步的判断。</p></section>
<footer>来源为本分支锁定的逐构型计分。重复动作和训练种子不增加独立来源数。<br><a href="ABC-C-results.md">验收报告</a>　<a href="../results/abc_c/decision.json">判定数据</a>　<a href="ABC-C-reproduction.md">复验说明</a></footer>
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
const names=[["accum","累计状态"],["history","完整历史"],["command","只读公开命令"],["peak","只读峰值"],["current","只读当前"],["variation","总变差公式"],["rule","已知积分律"]]
const group=info.extra.methods
function pick(k){
 const m=k==="equal"?group:D.scores,field=k==="loc"?"localized":"rank"
 const n=k==="equal"?info.extra.diagnostics.eligible:k==="loc"?D.local.eligible_pairs:D.main.eligible_pairs
 $("cohort").textContent=n+" 对可比 / 512 对"
 cards("cards",[["累计状态准确率",pct(m.accum[field]),"down"],["命令组准确率",pct(m.command[field])],["峰值组准确率",pct(m.peak[field])]])
 bars("ranks",names.map(([a,label])=>[label,m[a][field],a==="accum"?"teal":(["rule","variation"].includes(a)?"indigo":"dim"),pct(m[a][field])]),1)
 $("detail").textContent={cycle:"一次与六次加载的区别几乎可以仅靠命令判断。这道题不足以分辨模型是否记住了局部历史。",loc:"全局命令相同，局部变形位置不同。个别斜向键的历史峰值仍可能不同。",equal:"另一批 256 个全新来源。逐键历史峰值也相同。两种解析对照均比学习到的累计状态更准。"}[k]
}
options("which",[["cycle","一次与六次"],["loc","同命令不同位置"],["equal","同命令且同逐键峰值"]],"equal",pick);pick("equal")
table("body",["方法","概率误差","位置误差","速度误差","反力误差","时间误差"],names.map(([a,label])=>[label,...["brier","pos","vel","force","restricted_time"].map(k=>D.scores[a][k].toFixed(5))]))
bars("shift",names.map(([a,label])=>[label,group[a].changed,a==="accum"?"teal":"dim",pct(group[a].changed)]),.25)
</script>
</html>
'''

def build():
    info={"data":json.loads((DATA/"decision.json").read_text(encoding="utf8"))}
    info["extra"]=json.loads((DATA.parent/"abc_c_matched/decision.json").read_text(encoding="utf8"))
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
