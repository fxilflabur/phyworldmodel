"""Rebuild the offline results page from the locked per-case analysis."""
import argparse,json,csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"results/abc_a2"
HTML=ROOT/"docs/ABC-A2-review.html"
TEMPLATE=r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>多阶段动作分叉 · Physon</title>
<style>
:root{color-scheme:light;--paper:#f4f4ef;--ink:#162e32;--dim:#496267;--rule:#cdd8d3;--teal:#096c64;--rust:#aa4025;--tile:white;--bay:#dceae5;--indigo:#4a60a3}
*{box-sizing:border-box}body{margin:0;font:15px/1.65 "Segoe UI","Microsoft YaHei",system-ui,sans-serif;background:var(--paper);color:var(--ink);font-variant-numeric:tabular-nums}main{max-width:1110px;margin:auto;padding:30px 36px 48px}header{border-bottom:1px solid var(--rule);display:flex;gap:12px;flex-wrap:wrap;justify-content:space-between;padding:0 0 16px}small,.meta,.desc{color:var(--dim);font-size:13px}.meta{letter-spacing:.08em;font-weight:600}h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,4vw,42px);line-height:1.3;letter-spacing:-.03em;margin:22px 0 10px}h2{font-size:20px;line-height:1.5;margin-bottom:9px}h3{font-size:15px}p{max-width:78ch;line-height:1.8}section{margin-top:21px;padding:24px;background:var(--tile);border:1px solid var(--rule);border-radius:14px}.row,.options{display:flex;flex-wrap:wrap;gap:8px;align-items:center}.row{justify-content:space-between;gap:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(195px,100%),1fr));gap:14px;margin-top:19px}.grid>div{min-width:0}.big{font-size:clamp(23px,3.5vw,32px);font-weight:650;letter-spacing:-.025em;line-height:1.4}.muted{color:var(--dim)}.up{color:var(--rust)}.down{color:var(--teal)}button,select{font:inherit;min-height:38px;color:var(--ink);background:var(--tile);border:1px solid var(--rule);padding:6px 14px;border-radius:8px;cursor:pointer}select{max-width:100%}button:hover{background:var(--bay)}button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:#fff}input{accent-color:var(--teal)}.bars{margin:17px 0 8px}.bar{display:grid;grid-template-columns:158px 1fr 108px;align-items:center;gap:13px;padding:6px 0}.bar b{font-weight:600;text-align:right}.track{width:100%;background:var(--paper);height:13px;border-radius:4px}.fill{height:100%;background:var(--teal);border-radius:4px}.tag{color:var(--teal);font-size:13px;font-weight:650}a{color:var(--teal);text-underline-offset:3px}.tip{background:var(--bay);font-size:14px;padding:12px 16px;border-radius:8px;margin:15px 0 0}.tables{overflow:auto;margin-top:15px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--rule)}th:first-child,td:first-child{text-align:left}th{font-weight:600;color:var(--dim)}footer{margin-top:24px;color:var(--dim);font-size:13px;line-height:1.85}label{color:var(--dim)}canvas{display:block;max-width:100%}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--indigo);outline-offset:2px}
@media(max-width:680px){main{padding:16px 12px 28px}section{padding:14px}h2{font-size:18px}.bar{grid-template-columns:1fr auto;gap:4px 8px;font-size:14px;padding:7px 0}.track{grid-column:1/-1;grid-row:2;height:9px}.bar b{grid-row:1;grid-column:2}.options{gap:6px}button,select{font-size:14px;padding:6px 10px;min-height:42px}.grid{grid-template-columns:1fr 1fr}p{font-size:14px}}
</style>
<main>
<header><span class="meta">PHYSON　/　A2　·　2026.12.27</span><span class="desc">全 Transformer　·　独立确认</span></header>
<style>
#movie{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-top:18px}#movie figure{margin:0;min-width:0}#movie canvas{width:100%;aspect-ratio:1;background:#f4f7f5;border-radius:6px}#movie figcaption{font-size:14px;color:var(--dim);line-height:1.6;padding-top:6px}#movie figcaption strong{display:block;color:var(--ink)}.scrub{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-top:18px}.scrub input{min-width:120px;flex:1}.scrub output{min-width:80px}#history{width:100%;height:244px;margin-top:12px}.legend{display:flex;flex-wrap:wrap;gap:14px;align-items:center;font-size:13px;color:var(--dim)}.legend i{width:16px;height:4px;margin-right:6px;display:inline-block;vertical-align:middle}@media(max-width:780px){#movie{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}}
</style>
<h1>第一次推的位置相同，第二次换一边</h1>
<p>在同一块有缺口的板上比较两次等冲量动作，随后卸载再加载。圆圈标记本阶段的施力点。用“位移差”查看只改变第二次动作的结果。</p>
<section><div class="row"><h2>四路轨迹回放</h2><div class="options" id="movieMode"></div></div>
<div class="desc">开发样例 2 · 种子 101 · 边界夹持 · 1,600 个物元</div>
<div id="movie"></div><div class="row" style="margin-top:12px"><div class="options" id="colorMode"></div><span class="desc" id="scaleLabel"></span></div>
<div class="scrub"><button id="play" type="button">播放</button><input type="range" min="0" max="32" step="1" id="frame" aria-label="时刻" value="27"><output id="frameNumber"></output></div>
<div class="tip" id="phase"></div><p class="desc">记录分叉后的新增断键。回放用点坐标绝对位移，按 1/4096 格距量化。开发样例不进入确认。</p></section>
<section><div class="row"><h2>第二次施力后的响应</h2><div class="options" id="bg"></div></div>
<div class="desc">只统计两侧直接脉冲和夹持带以外的物元。单位为格距，越低越好。</div>
<div class="row" style="margin-top:12px"><select id="panel" aria-label="测试面板"><option value="test">同分布 · 256 个来源</option><option value="place">新位置与间隔 · 64 个来源</option><option value="width">新脉宽与卸载 · 64 个来源</option><option value="low">低载 · 64 个来源</option></select><div class="tag" id="verdict"></div></div>
<div id="cards" class="grid" aria-live="polite"></div><div class="bars" id="values"></div><p class="desc" id="interval"></p>
</section>
<section><div class="row"><h2>第二次动作后的每一帧</h2><div class="options" id="origin"></div></div>
<div class="legend"><span><i style="background:#096c64"></i>模型响应幅度</span><span><i style="background:#4a60a3"></i>参考响应幅度</span><span><i style="background:#aa4025"></i>向量差误差</span></div>
<canvas id="history" aria-label="第二次动作后各帧的响应与误差"></canvas><p class="desc">幅度先取模，误差先相减再取模。横轴为真实帧号。起点选择只影响曲线。</p>
</section>
<section><h2>运动和断裂是否也改善？</h2><div class="tables" id="full"></div></section>
<footer>来源为本分支锁定的逐构型计分。重复动作和训练种子不增加独立来源数。<br><a href="ABC-A2-results.md">验收报告</a>　<a href="../results/abc_a2/decision.json">判定数据</a>　<a href="ABC-A2-reproduction.md">复验说明</a></footer>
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
let background="clamp",start="19",version="act",timer=0,paint="damage"
const raw=Uint8Array.from(atob(info.replay),c=>c.charCodeAt(0)),view=new DataView(raw.buffer)
const names=["左 → 左","左 → 右","右 → 左","右 → 右"]
if(raw.length!==2112000)throw Error("Invalid replay length")
$("movie").innerHTML=names.map((n,i)=>'<figure><canvas width="650" height="650" id="trajectory'+i+'" aria-label="'+n+'"></canvas><figcaption><strong>'+n+'</strong><span id="count'+i+'"></span></figcaption></figure>').join("")
function draw(){
 let j=Number($("frame").value);$("frameNumber").textContent="第 "+(j+19)+" / 51 帧"
 $("scaleLabel").textContent=paint==="damage"?"青色为零，橙色越深表示相邻新增断键越多":"与同起点、第二次推向相反侧的位移差 · 青色为零，深橙色为 0.02 格距及以上"
 $("phase").textContent=j===0?"分叉起点":j<=12?"第一段 · 同侧前缀完全相同":j<=21?"第二段 · 改变作用位置":"卸载与再加载"
 for(let i=0;i<4;i++){
  let offset=(((version==="act"?0:4)+i)*33+j)*8000
  let el=$("trajectory"+i),ctx=el.getContext("2d"),sum=0
  ctx.clearRect(0,0,650,650)
  for(let p=0;p<1600;p++){
   let x=(Math.floor(p/40)-19.5)+view.getInt16(offset+p*4,true)/4096
   let y=(p%40-19.5)+view.getInt16(offset+p*4+2,true)/4096
   let n=raw[offset+6400+p];sum+=n
   const here=offset+p*4,baseline=here+(i%2?-1:1)*33*8000
   const mag=Math.hypot(view.getInt16(here,true)-view.getInt16(baseline,true),view.getInt16(here+2,true)-view.getInt16(baseline+2,true))/4096
   const level=paint==="damage"?n:mag===0?0:mag<.002?1:mag<.02?4:7
   ctx.fillStyle=level===0?"#216963":level<3?"#deb36a":level<6?"#da7240":"#983720"
   ctx.beginPath();ctx.arc(325+x*14.8,325-y*14.8,level?5.7:4.2,0,2*Math.PI);ctx.fill()
   if(p===info.centres[j<=12?Math.floor(i/2):i%2]){
    ctx.lineWidth=4.5;ctx.strokeStyle="#272479";ctx.beginPath();ctx.arc(325+x*14.8,325-y*14.8,34,0,2*Math.PI);ctx.stroke()
   }
  }
  $("count"+i).textContent="新增断键 "+(sum/2)+" 条"
 }
}
function stop(){clearInterval(timer);timer=0;$("play").textContent="播放"}
$("play").onclick=()=>{if(timer)return stop();if(+$("frame").value>=32)$("frame").value=0;draw();$("play").textContent="暂停";timer=setInterval(()=>{let f=+$("frame").value;$("frame").value=f+1;draw();if(f>=31)stop()},150)}
$("frame").oninput=()=>{stop();draw()}
options("movieMode",[["act","模型预测"],["truth","参考轨迹"]],version,v=>{version=v;draw()})
options("colorMode",[["damage","断裂分布"],["response","位移差"]],paint,v=>{paint=v;draw()})
function chart(){
 const el=$("history"),w=Math.round(el.getBoundingClientRect().width),h=244,dpi=window.devicePixelRatio||1
 const c=info.curves[background+"_"+$("panel").value+"_"+start]
 el.width=w*dpi;el.height=h*dpi
 let ctx=el.getContext("2d");ctx.scale(dpi,dpi)
 let scale=Math.max(...c.err,...c.amp,...c.mag)*1.08
 let L=64,R=w-14,H=h-36,x=i=>L+(R-L)*i/(c.err.length-1),y=v=>H-(H-14)*v/scale
 ctx.font="12px Segoe UI, sans-serif";ctx.fillStyle="#496267";ctx.textAlign="right"
 for(let i=0;i<=4;i++){let v=i*scale/4;ctx.fillText(v.toFixed(5),L-7,y(v)+3);ctx.strokeStyle="#e1e8e5";ctx.beginPath();ctx.moveTo(L,y(v));ctx.lineTo(R,y(v));ctx.stroke()}
 ctx.textAlign="center";for(const i of [0,1,2,3,4].map(j=>Math.round((c.err.length-1)*j/4)))ctx.fillText(String(Number(start)+32-c.err.length+i+1),x(i),H+24)
 for(const [key,color] of [["amp","#4a60a3"],["mag","#096c64"],["err","#aa4025"]]){ctx.strokeStyle=color;ctx.lineWidth=2.3;ctx.beginPath();c[key].forEach((v,i)=>i?ctx.lineTo(x(i),y(v)):ctx.moveTo(x(i),y(v)));ctx.stroke()}
}

const methods=[["joint","成对联合训练"],["single","无配对损失"],["masked","屏蔽动作特征"],["ft2","原 FT2"],["a1","原 A"],["elastic","标定弹性图"],["external","仅外力"]]
function update(){
 const name=$("panel").value,q=D.panels[background][name],t=q.table
 const val=t.joint,d=q.effects.ft2
 $("verdict").textContent=name==="test"?(Object.values(D.checks[background]).every(Boolean)?"联合通过":"联合未通过"):"独立报告"
 cards("cards",[["相对 FT2",diff(d.relative),d.relative<0?"down":"up"],["相对原 A",diff(q.effects.a1.relative)],["异序误差",val.order.toFixed(6)],["断键 F1",val.f1===null?"无正例":val.f1.toFixed(4)]])
 const rows=methods.map(([k,label])=>[label,t[k].gap,k==="joint"?"teal":k==="ft2"?"indigo":"dim",t[k].gap.toFixed(7)])
 bars("values",rows,Math.max(...rows.map(r=>r[1])))
 $("interval").textContent="相对 FT2 的误差绝对差值 · 98.75% 区间 ["+d.corrected_lo.toFixed(7)+", "+d.corrected_hi.toFixed(7)+"]，"+d.lower_seeds+" / 8 个种子改善。"
 table("full",["方法","末帧位置","末帧速度","动能绝对误差","新增断键 F1"],methods.slice(0,5).map(([k,n])=>[n,...["pos","vel","ke","f1"].map(p=>t[k][p]===null?"无正例":t[k][p].toFixed(6))]))
 chart()
}
options("bg",[["clamp","边界夹持"],["field","全场伺服"]],background,z=>{background=z;update()})
options("origin",[["19","19 帧起"],["32","32 帧起"]],start,z=>{start=z;chart()})
$("panel").onchange=update;window.addEventListener("resize",chart);draw();update()
</script>
</html>
'''

def build():
    info={"data":json.loads((DATA/"decision.json").read_text(encoding="utf8"))}
    import hashlib
    demo=DATA.parent/"abc_a2_delivery"
    info["centres"]=json.loads((demo/"centres.json").read_text())
    f=demo/"motion.b64"
    if f.exists():info["replay"]=f.read_text(encoding="ascii").strip()
    else:info["replay"]=HTML.read_text(encoding="utf8").split('"replay":"',1)[1].split('"',1)[0]
    assert hashlib.sha256(info["replay"].encode("ascii")).hexdigest()==f.with_suffix(".sha256").read_text().strip()
    curves={}
    for f in sorted((DATA/"records/a-confirm").glob("confirm_*.json")):
        q=json.loads(f.read_text(encoding="utf8"))["result"]
        series=curves.setdefault(q["bg"]+"_"+q["split"]+"_"+str(q["origin"]),[])
        series.extend(v for v in q["curves"] if v["arm"]=="joint")
    assert len(curves)==16
    info["curves"]={k:{key:[sum(v[raw][i] for v in series)/len(series) for i in range(len(series[0]["gap"]))] for key,raw in (("err","gap"),("amp","ref"),("mag","pred"))} for k,series in curves.items()}
    for bg in ("field","clamp"):
        for cohort,report in info["data"]["panels"][bg].items():
            for origin in ("19","32"):
                line=info["curves"][bg+"_"+cohort+"_"+origin]["err"]
                assert abs(sum(line)/len(line)-report["table"]["joint"]["by_start"][origin])<1e-7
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
