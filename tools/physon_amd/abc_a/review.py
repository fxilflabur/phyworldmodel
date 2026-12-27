"""Rebuild the offline results page from the locked per-case analysis."""
import argparse,json,csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"results/abc_a"
HTML=ROOT/"docs/ABC-A-review.html"
TEMPLATE=r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>局部干预的四条未来 · Physon</title>
<style>
:root{color-scheme:light;--paper:#f4f4ef;--ink:#162e32;--dim:#496267;--rule:#cdd8d3;--teal:#096c64;--rust:#aa4025;--tile:white;--bay:#dceae5;--indigo:#4a60a3}
*{box-sizing:border-box}body{margin:0;font:15px/1.65 "Segoe UI","Microsoft YaHei",system-ui,sans-serif;background:var(--paper);color:var(--ink);font-variant-numeric:tabular-nums}main{max-width:1110px;margin:auto;padding:30px 36px 48px}header{border-bottom:1px solid var(--rule);display:flex;gap:12px;flex-wrap:wrap;justify-content:space-between;padding:0 0 16px}small,.meta,.desc{color:var(--dim);font-size:13px}.meta{letter-spacing:.08em;font-weight:600}h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,4vw,42px);line-height:1.3;letter-spacing:-.03em;margin:22px 0 10px}h2{font-size:20px;line-height:1.5;margin-bottom:9px}h3{font-size:15px}p{max-width:78ch;line-height:1.8}section{margin-top:21px;padding:24px;background:var(--tile);border:1px solid var(--rule);border-radius:14px}.row,.options{display:flex;flex-wrap:wrap;gap:8px;align-items:center}.row{justify-content:space-between;gap:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(195px,100%),1fr));gap:14px;margin-top:19px}.grid>div{min-width:0}.big{font-size:clamp(23px,3.5vw,32px);font-weight:650;letter-spacing:-.025em;line-height:1.4}.muted{color:var(--dim)}.up{color:var(--rust)}.down{color:var(--teal)}button,select{font:inherit;min-height:38px;color:var(--ink);background:var(--tile);border:1px solid var(--rule);padding:6px 14px;border-radius:8px;cursor:pointer}select{max-width:100%}button:hover{background:var(--bay)}button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:#fff}input{accent-color:var(--teal)}.bars{margin:17px 0 8px}.bar{display:grid;grid-template-columns:158px 1fr 108px;align-items:center;gap:13px;padding:6px 0}.bar b{font-weight:600;text-align:right}.track{width:100%;background:var(--paper);height:13px;border-radius:4px}.fill{height:100%;background:var(--teal);border-radius:4px}.tag{color:var(--teal);font-size:13px;font-weight:650}a{color:var(--teal);text-underline-offset:3px}.tip{background:var(--bay);font-size:14px;padding:12px 16px;border-radius:8px;margin:15px 0 0}.tables{overflow:auto;margin-top:15px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--rule)}th:first-child,td:first-child{text-align:left}th{font-weight:600;color:var(--dim)}footer{margin-top:24px;color:var(--dim);font-size:13px;line-height:1.85}label{color:var(--dim)}canvas{display:block;max-width:100%}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--indigo);outline-offset:2px}
@media(max-width:680px){main{padding:16px 12px 28px}section{padding:14px}h2{font-size:18px}.bar{grid-template-columns:1fr auto;gap:4px 8px;font-size:14px;padding:7px 0}.track{grid-column:1/-1;grid-row:2;height:9px}.bar b{grid-row:1;grid-column:2}.options{gap:6px}button,select{font-size:14px;padding:6px 10px;min-height:42px}.grid{grid-template-columns:1fr 1fr}p{font-size:14px}}
</style>
<main>
<header><span class="meta">PHYSON　/　A　·　2026.12.27</span><span class="desc">全 Transformer　·　独立确认</span></header>
<style>
#movie{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-top:18px}#movie figure{margin:0;min-width:0}#movie canvas{width:100%;aspect-ratio:1;background:#f4f7f5;border-radius:6px}#movie figcaption{font-size:14px;color:var(--dim);line-height:1.6;padding-top:6px}#movie figcaption strong{display:block;color:var(--ink)}.scrub{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-top:18px}.scrub input{min-width:120px;flex:1}.scrub output{min-width:80px}#history{width:100%;height:244px;margin-top:12px}.legend{display:flex;flex-wrap:wrap;gap:14px;align-items:center;font-size:13px;color:var(--dim)}.legend i{width:16px;height:4px;margin-right:6px;display:inline-block;vertical-align:middle}@media(max-width:780px){#movie{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}}
</style>
<h1>同一块板，四种后续动作</h1>
<p>第 19 帧末复制完全相同的世界状态。边界继续受控，板的内部自由响应。圆圈标出受力位置。切换到位移差可以查看局部动作如何影响远处。</p>
<section>
<div class="row"><h2>四路回放</h2><div class="options" id="movieMode"></div></div>
<div class="desc">固定开发样例 2 · 种子 101 · 1,600 个物元 · 15,130 条候选连接</div>
<div id="movie"></div>
<div class="row" style="margin-top:12px"><div class="options" id="colorMode"></div><span class="desc" id="scaleLabel"></span></div>
<div class="scrub"><button id="play" type="button">播放</button><input type="range" min="0" max="32" step="1" id="frame" aria-label="预测帧" value="29"><output id="frameNumber"></output></div>
<div class="tip">计数从分叉后开始。四个窗口均使用仿真得到的坐标，按 1/4096 格距量化显示。该样例不进入独立验收。</div>
</section>
<section><div class="row"><h2>左右施力的响应误差</h2><div id="bg" class="options"></div></div>
<p class="desc">在没有受到直接脉冲、也没有被夹持的物元上，比较两支预测位移之差与参考位移之差。单位为格距，越低越好。</p>
<div class="row" style="margin-top:14px"><select id="panel" aria-label="独立面板"><option value="test">同分布 · 256 个来源</option><option value="place">未见施力位置 · 64 个来源</option><option value="width">未见脉冲宽度 · 64 个来源</option><option value="low">低载 · 64 个来源</option></select><div id="gate" class="tag"></div></div>
<div id="cards" class="grid" aria-live="polite"></div><div id="resolution" class="bars"></div><p id="interval" class="desc"></p>
</section>
<section><div class="row"><h2>随预测时长的变化</h2><div id="origin" class="options"></div></div>
<div class="legend"><span><i style="background:#096c64"></i>模型响应幅度</span><span><i style="background:#4a60a3"></i>真实响应幅度</span><span><i style="background:#aa4025"></i>响应误差</span></div>
<canvas id="history" aria-label="连续三十二帧的响应幅度和误差"></canvas>
<p class="desc">两条幅度曲线分别取向量的模，误差曲线先做向量相减再取模。这里是相应面板的来源和训练种子均值。</p>
</section>
<footer>来源为本分支锁定的逐构型计分。重复动作和训练种子不增加独立来源数。<br><a href="ABC-A-results.md">验收报告</a>　<a href="../results/abc_a/decision.json">判定数据</a>　<a href="ABC-A-reproduction.md">复验说明</a></footer>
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
const names=["继续加载","平滑卸载","左侧脉冲","右侧脉冲"]
if(raw.length!==2112000)throw Error("Invalid replay length")
$("movie").innerHTML=names.map((n,i)=>'<figure><canvas width="650" height="650" id="trajectory'+i+'" aria-label="'+n+'"></canvas><figcaption><strong>'+n+'</strong><span id="count'+i+'"></span></figcaption></figure>').join("")
function draw(){
 let j=Number($("frame").value);$("frameNumber").textContent="第 "+(j+19)+" / 51 帧"
 $("scaleLabel").textContent=paint==="damage"?"青色为零，橙色越深表示相邻新增断键越多":"相对继续加载的距离 · 青色为零，深橙色为 0.02 格距及以上"
 for(let i=0;i<4;i++){
  let offset=(((version==="act"?0:4)+i)*33+j)*8000
  let el=$("trajectory"+i),ctx=el.getContext("2d"),sum=0
  ctx.clearRect(0,0,650,650)
  for(let p=0;p<1600;p++){
   let x=(Math.floor(p/40)-19.5)+view.getInt16(offset+p*4,true)/4096
   let y=(p%40-19.5)+view.getInt16(offset+p*4+2,true)/4096
   let n=raw[offset+6400+p];sum+=n
   const here=offset+p*4,baseline=here-i*33*8000
   const mag=Math.hypot(view.getInt16(here,true)-view.getInt16(baseline,true),view.getInt16(here+2,true)-view.getInt16(baseline+2,true))/4096
   const level=paint==="damage"?n:mag===0?0:mag<.002?1:mag<.02?4:7
   ctx.fillStyle=level===0?"#216963":level<3?"#deb36a":level<6?"#da7240":"#983720"
   ctx.beginPath();ctx.arc(325+x*14.8,325-y*14.8,level?5.7:4.2,0,2*Math.PI);ctx.fill()
   if(i>1 && p===info.centres[i-2]){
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
 let L=64,R=w-14,H=h-36,x=i=>L+(R-L)*i/31,y=v=>H-(H-14)*v/scale
 ctx.font="12px Segoe UI, sans-serif";ctx.fillStyle="#496267";ctx.textAlign="right"
 for(let i=0;i<=4;i++){let v=i*scale/4;ctx.fillText(v.toFixed(5),L-7,y(v)+3);ctx.strokeStyle="#e1e8e5";ctx.beginPath();ctx.moveTo(L,y(v));ctx.lineTo(R,y(v));ctx.stroke()}
 ctx.textAlign="center";for(const i of [0,7,15,23,31])ctx.fillText(String(Number(start)+i+1),x(i),H+24)
 for(const [key,color] of [["amp","#4a60a3"],["mag","#096c64"],["err","#aa4025"]]){ctx.strokeStyle=color;ctx.lineWidth=2.3;ctx.beginPath();c[key].forEach((v,i)=>i?ctx.lineTo(x(i),y(v)):ctx.moveTo(x(i),y(v)));ctx.stroke()}
}
function update(){
 const k=$("panel").value,p=D.results[background],s=p.splits[k],b=s.table,cal=s.effects.cal,masked=s.effects.masked
 $("gate").textContent=k==="test"?(p.accepted?"联合验收通过":"未通过联合验收"):"单独报告"
 cards("cards",[["相对标定物理对照",diff(cal.relative),cal.relative<0?"down":"up"],["相对屏蔽动作对照",(masked.relative>0?"+":"")+pct(masked.relative,4)],["末帧位置误差",b.act.pos.toFixed(6)],["新增断键 F1",b.act.f1===null?"无正例":b.act.f1.toFixed(4)]])
 const rows=[["act","动作 Transformer"],["masked","屏蔽动作输入"],["base","原 FT2"],["cal","标定弹性图"],["fixed","固定弹性图"],["none","无内力"]].map(([id,name])=>[name,b[id].response,id==="act"?"teal":id==="cal"?"indigo":"dim",b[id].response.toFixed(7)])
 bars("resolution",rows,Math.max(...rows.map(r=>r[1])))
 $("interval").textContent="与标定物理对照的误差差值区间 ["+cal.corrected_lo.toFixed(7)+", "+cal.corrected_hi.toFixed(7)+"] · "+cal.lower_seeds+" / 8 个种子降低 · 双侧 97.5%"
 chart()
}
options("bg",[["clamp","边界夹持"],["field","全场伺服"]],background,v=>{background=v;update()})
options("origin",[["19","19 帧起"],["32","32 帧起"]],start,v=>{start=v;chart()})
$("panel").onchange=update;window.addEventListener("resize",chart);draw();update()
</script>
</html>
'''

def build():
    info={"data":json.loads((DATA/"decision.json").read_text(encoding="utf8"))}
    import hashlib
    f=DATA.parent/"abc_a_delivery/motion.b64"
    info["centres"]=json.loads((f.parent/"centres.json").read_text(encoding="utf-8"))
    if f.exists():
        info["replay"]=f.read_text(encoding="ascii").strip()
    else:
        info["replay"]=HTML.read_text(encoding="utf8").split('"replay":"',1)[1].split('"',1)[0]
    assert hashlib.sha256(info["replay"].encode("ascii")).hexdigest()==f.with_suffix(".sha256").read_text().strip()
    assert len(info["replay"])==2816000
    curves={}
    for f in sorted((DATA/"records/a-confirm").glob("confirm_*.json")):
        q=json.loads(f.read_text(encoding="utf8"))["result"]
        series=curves.setdefault(q["bg"]+"_"+q["split"]+"_"+str(q["origin"]),[])
        series.extend(v for v in q["curves"] if v["arm"]=="act")
    assert len(curves)==16
    info["curves"]={k:{key:[sum(v[key][i] for v in series)/len(series) for i in range(32)] for key in ("amp","err","mag")} for k,series in curves.items()}
    for bg in ("field","clamp"):
        for cohort,report in info["data"]["results"][bg]["splits"].items():
            for origin in ("19","32"):
                line=info["curves"][bg+"_"+cohort+"_"+origin]["err"]
                assert abs(sum(line)/32-report["table"]["act"]["by_start"][origin])<1e-7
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
