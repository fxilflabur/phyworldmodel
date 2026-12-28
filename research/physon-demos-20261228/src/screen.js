'use strict';
const $=id=>document.getElementById(id), clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const tabs=[
 ['同一物体换动作','01   /   三维试件     ·     FT19 + FT10 + FT20-V','同一块材料，换个动作会怎样？','先从表面试探估计内部，再固定这份估计。切换动作或拖动画面旋转，观察红色断键和运动轨迹。','FT19 反演 · FT10 三维推演 · FT20-V 传力保护 / 非测试示例'],
 ['相机纠偏','02   /   观测修正     ·     FT18','途中被推了一下，相机能看出来吗？','切换有无额外冲击，比较四种校正策略。第 96 步相机停拍，最后 64 步完全靠模型推演。','FT18 首轮在线观测 / 三台模拟 RGB-D 相机，示例展示彩色通道'],
 ['薄板裂纹','03   /   二维断裂     ·     FT7','只多看四次，能少漏掉多少条裂纹？','左边是参考程序，右边是模型。红色为漏报，黄色为误报。试试第 48 帧停测后，差距如何变化。','FT7 · 40 × 40 薄板，15,130 条候选连接 / 单个演示样例'],
 ['你来选动作','04   /   任务规划     ·     A5 × C5','既要推到位，也要尽量少破坏','选择任务和损伤代价，再点选动作。每个数都来自该动作在独立物理程序中的执行结果，成本越低越好。','A5 × C5 · 4 组示例 × 2 件 × 20 个目标 × 18 个可执行程序 / 非总体通过率'],
 ['上游碎杯对照','05   /   GITEE     ·     钢球撞杯','同一只杯子，加运动参考有什么区别？','比较仿真、只给首帧、给运动参考三种画面。另可单看由上游模型决定断裂、Blender 负责运动的演示。','Gitee · hubinix/phyworldmodel / docs/assets/impact_m1 · M3 与首版 M4 资料']];
const A={strike:'正撞',side:'侧撞',twist:'扭转',cycle:'交替施力',notch:'切槽后撞击'};
const S={off:'不修正',fixed:'固定时刻',always:'每次修正',online:'按证据修正'};
const B={OPEN:'不再看',X_HR:'看位置',XB_HR:'看位置和连接'};
const s={tab:0,size:'long',act:'notch',strategy:'d',shock:'kick',sense:'online',plate:'X_HR',ghost:false,core:true,visible:false,i:31,az:-.67,el:.43,playing:false,zoom:1};
let pack,tr,ref,limit=40,requestId=0,filmTimer=0,filmActive=false;
const sky='#8ec8ff',mint='#57d7bd',gold='#ffbb68',red='#ff665e',dim='#a6c1c9';
function getBytes(obj,key,small=false){
 if(typeof obj[key]!=='string')return obj[key];
 const u=Uint8Array.from(atob(obj[key]),x=>x.charCodeAt(0));
 return obj[key]=small?u:new Int16Array(u.buffer)
}
function choose(key,title,labels,selected){
 return '<div class="setting"><span class="label">'+title+'</span><div class="set" role="group" aria-label="'+title+'">'+Object.entries(labels).map(([k,v])=>'<button data-key="'+key+'" data-value="'+k+'" aria-pressed="'+(String(selected)===k)+'">'+v+'</button>').join('')+'</div></div>'
}
function tick(k,title){return '<label><input type="checkbox" data-tick="'+k+'" '+(s[k]?'checked':'')+'>'+title+'</label>'}
function facts(items){return items.map(([label,v,imp])=>'<div class="fact '+(imp?'important':'')+'"><span>'+label+'</span><strong>'+v+'</strong></div>').join('')}
function info(t,v){$('insight').innerHTML='<b>'+t+'</b>'+v}
function key(labels){$('legend').innerHTML=labels.map(([v,c])=>'<span><i style="--c:'+c+'"></i>'+v+'</span>').join('')}
function cue(x){$('sceneName').textContent=x}
function loadPhysics(){
 let u='';
 if(s.tab===0){
  pack=DATA.action[s.size][s.act];tr=pack[s.strategy];ref=pack.t;
  u=choose('size','01  选择试件',{normal:'标准块 6×5×5',long:'加长块 8×5×5'},s.size)+choose('act','02  换一个动作',A,s.act)+choose('strategy','03  比较推演方式',{d:'原模型',g:'支撑保护',t:'参考解'},s.strategy);
  u+='<div class="ticks">'+tick('core','显示内部材料')+(s.strategy!=='t'?tick('ghost','叠加参考位置'):'')+'</div>';
  key([['靶体',mint],...(!['twist','cycle'].includes(s.act)?[['撞击体',gold]]:[]),['新断开的键',red],...(s.core?[['内部成分',sky]]:[])]);cue((s.size==='long'?'加长块':'标准块')+'  /  '+A[s.act]);
  const txt={strike:'小块朝目标块撞来。换成侧撞时，内部估计保持不变，但受力方向不同。',side:'撞击来自另一个方向。比较同一时刻两种动作留下的断裂。',twist:'两端反向受力，不使用撞击体。模型同时计算内部的拉伸、扭转和断裂。',cycle:'连续改变施力方向。此处只画受力的目标块，没有撞击体参与。',notch:'反演后移除五个表面点，再让小块撞上去。缺口本身不算新增断裂。'};
  info('同一估计，独立分叉',txt[s.act]+' 五个动作共用初态编号 '+pack.digest+'。换尺寸会重新探测。')
 }else if(s.tab===1){
  pack=DATA.sense[s.shock];tr=pack[s.sense];ref=pack.t;
  u=choose('shock','物理条件',{kick:'第 50 步受扰',still:'无额外扰动'},s.shock)+choose('sense','相机校正策略',S,s.sense);
  u+='<div class="ticks">'+tick('ghost','叠加参考位置')+'</div><div style="margin-top:14px"><img id="sensorImage" alt="最近一次可用的三路模拟相机图像"><small id="sensorText"></small></div>';
  key([['靶体',mint],['撞击体',gold],['新增断裂',red],...(s.ghost?[['参考位置',dim]]:[])]);cue(s.shock==='kick'?'有额外扰动':'无额外扰动');
  info('先看第 56 步，再看终点',s.shock==='kick'?'第 50 步受到干扰，第 56 步才有下一张图。固定策略只在第 44 步判断一次，已经错过机会。':'没有突然的外力，按证据修正会保持原预测。每次都采纳观测，反而可能引入测量噪声。')
 }else{
  pack=DATA.plate;tr=pack[s.plate];ref=pack.reference;
  u=choose('plate','第 32 帧以后，模型还能看到什么？',B,s.plate)+'<div class="ticks">'+tick('visible','标出四次测量时可见的点')+'</div>';
  key([['已知起点',dim],['命中',mint],['漏报',red],['误报',gold]]);cue('40 × 40  /  左侧有缺口');
  info('断在哪里，比断多少更重要','只统计第 32 帧以后新断的连接。即使总数接近，断错位置也可能破坏真实支撑。切换观测方式，查看同一块板的差异。')
 }
 for(const k of ['a','b'])getBytes(pack,k);
 if(s.tab<2)getBytes(pack,'wire');
 for(const o of [tr,ref]){getBytes(o,'x');getBytes(o,'f')}
 $('params').innerHTML=u;$('view').hidden=s.tab===2;
 limit=s.tab===2?32:40;$('time').max=limit;s.i=clamp(s.i,0,limit);
 draw()
}
function fit(cv){
 const w=cv.clientWidth,h=cv.clientHeight,d=Math.min(2,devicePixelRatio||1);
 if(cv.width!==Math.round(w*d)||cv.height!==Math.round(h*d)){cv.width=Math.round(w*d);cv.height=Math.round(h*d)}
 const g=cv.getContext('2d');g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,w,h);return[g,w,h]
}
function textAt(g,x,y,v,c=dim,sz=12,alignment='left'){
 g.fillStyle=c;g.font=sz+'px "Microsoft YaHei",sans-serif';g.textAlign=alignment;g.fillText(v,x,y)
}
function seg(g,a,b){g.moveTo(a[0],a[1]);g.lineTo(b[0],b[1])}
function grid(g,w,h){
 g.fillStyle='rgba(166,211,215,.115)';
 for(let x=12;x<w;x+=24)for(let y=44;y<h-42;y+=24)g.fillRect(x,y,1.1,1.1)
}
function sphere(g,x,y,r,c){
 g.beginPath();g.arc(x,y,r,0,2*Math.PI);g.fillStyle=c;g.fill()
}
function p3(g,w,h){
 const {a,b,n,bound,wire}=pack,t=4*(s.fraction??s.i),z=Math.cos(s.az),y=Math.sin(s.az),e=Math.sin(s.el),f=Math.cos(s.el);
 const hide=s.tab===0&&['twist','cycle'].includes(s.act),N=hide?bound:n;
 const proj=(x0,y0,z0)=>[x0*z-y0*y,(x0*y+y0*z)*e-z0*f,(x0*y+y0*z)*f+z0*e];
 function point(o,id,fr){let k=(fr*n+id)*3;return proj(o.x[k]/3000,o.x[k+1]/3000,o.x[k+2]/3000)}
 const key=[s.az,s.el,N,s.tab,s.act,s.size,s.shock,w,h].join(',');
 if(pack.boundKey!==key){
  const bounds=[Infinity,-Infinity,Infinity,-Infinity];
  for(let fr=0;fr<=40;fr+=2)for(let i=0;i<N;i++){
   const u=point(ref,i,fr);
   bounds[0]=Math.min(bounds[0],u[0]);bounds[1]=Math.max(bounds[1],u[0]);bounds[2]=Math.min(bounds[2],u[1]);bounds[3]=Math.max(bounds[3],u[1])
  }
  pack.ext=bounds;pack.boundKey=key
 }
 const [x0,x1,y0,y1]=pack.ext;
 const ratio=Math.min((w-47)/(x1-x0),(h-109)/(y1-y0))*.94*s.zoom;
 function xy(o,i){let [x,y,z]=point(o,i,s.i);if(s.fraction!==undefined&&s.i<40){const nx=point(o,i,s.i+1),l=s.fraction-s.i;x+=l*(nx[0]-x);y+=l*(nx[1]-y);z+=l*(nx[2]-z)}return [(x-(x0+x1)/2)*ratio+w/2,(y-(y0+y1)/2)*ratio+h/2-2,z]}
 let pts=Array.from({length:N},(_,i)=>xy(tr,i));
 if(s.ghost&&tr!==ref){
  g.lineWidth=1;g.strokeStyle='rgba(237,254,255,.52)';g.beginPath();
  for(let i=0;i<N;i++){let q=xy(ref,i);g.moveTo(q[0]+3.7,q[1]);g.arc(q[0],q[1],3.7,0,Math.PI*2)}g.stroke()
 }
 for(const body of [0,1]){
  g.beginPath();
  for(const j of wire)if((a[j]>=bound?1:0)===body&&b[j]<N&&tr.f[j]>t)seg(g,pts[a[j]],pts[b[j]]);
  g.lineWidth=1.08;g.strokeStyle=body?'rgba(255,181,99,.56)':'rgba(126,221,210,.41)';g.stroke()
 }
 const order=Array.from({length:N},(_,i)=>i).sort((i,j)=>pts[i][2]-pts[j][2]);
 for(const i of order){
  let [x,y,z]=pts[i];let r=clamp(ratio*.125,2.5,6.3),col=i>=bound?gold:mint;
  if(s.tab===0&&s.core&&pack.mix[i]>=0){let m=s.strategy==='t'?pack.realMix[i]:pack.mix[i];col='hsl('+(189+76*m)+',85%,'+(66+11*m)+'%)';r*=1.3}
  g.globalAlpha=clamp(.84+z*.04,.47,1);
  sphere(g,x,y,r+.8,'#14303c');sphere(g,x,y,r,col);sphere(g,x-r*.22,y-r*.32,r*.29,'#e6fff873');
 }
 g.globalAlpha=1;
 let ct=0,gt=0,initial=0,common=0;
 for(let j=0;j<tr.f.length;j++){
  if(b[j]>=bound)continue;
  const rr=ref.f[j]>0&&ref.f[j]<=t;if(rr)gt++;
  if(!tr.f[j]){initial++;continue}
  if(tr.f[j]>t)continue;
  ct++;if(rr)common++;let p=pts[a[j]],q=pts[b[j]];
  g.beginPath();seg(g,p,q);g.strokeStyle=red;g.lineWidth=t-tr.f[j]<12?2.8:1.7;g.stroke();
  sphere(g,(p[0]+q[0])/2,(p[1]+q[1])/2,t-tr.f[j]<12?3.2:2.2,'#ff9583')
 }
 if(w>540){
  for(let [v,l,col] of [[[1,0,0],'X',red],[[0,1,0],'Y',mint],[[0,0,1],'Z',sky]]){
   let q=proj(...v);g.beginPath();seg(g,[59,h-89],[59+q[0]*28,h-89+q[1]*28]);g.strokeStyle=col;g.lineWidth=1.5;g.stroke();textAt(g,59+37*q[0],h-86+q[1]*37,l,col,10,'center')
  }
 }
 if(s.fraction!==undefined)return {ct,gt,common};
 if(s.tab===0){
  $('facts').innerHTML=facts([['目标块新增断键',ct+' 条',true],['参考解新增 / 对上位置',gt+' / '+common+' 条'],['起点缺键 · 单独计数',initial+' 条'],['目标块平均位置误差',tr.err[s.i].toFixed(5)+' 格']])
 }else{
  let j=pack.dates.filter(d=>d<=t).length-1, opened=pack.monitor.findIndex(m=>m[0]>.5);
  let shot=$('sensorImage');shot.hidden=j<0;if(j>=0&&shot.dataset.f!==String(j)){shot.src=pack.cameras[j];shot.dataset.f=String(j)}
  $('sensorText').textContent=j<0?'第 8 步起提供图像':'第 '+pack.dates[j]+' 步 · 三视角实测包'+(t>96?' · 已停止观测':'')+(s.sense==='off'?' · 本组不读取':'');
  const verdict=s.sense==='off'?'关闭':s.sense==='online'?(opened>=0&&t>=pack.dates[opened]?'第 '+pack.dates[opened]+' 步启动':'未启动'):s.sense==='always'?'每次观测':'第 44 步判断';
  $('facts').innerHTML=facts([['当前策略',verdict],['全部物元平均位置误差',tr.all[s.i].toFixed(5)+' 格',true],['同一步不校正',pack.off.all[s.i].toFixed(5)+' 格']])
 }
}
function p2(g,w,h){
 const ff=32+s.i,kk=ff*4,side=Math.min((w-50)/2,h-140),scale=side/44;
 const {a,b}=pack;
 let tp=0,fn=0,fp=0,measure=pack.dates.indexOf(ff);
 if(measure>=0)getBytes(pack.seen,measure,true);
 for(let panel=0;panel<=1;panel++){
  const obj=panel?tr:ref,xx=w*(panel?.745:.255),cy=h/2+2;
  textAt(g,xx,cy-side/2-11,panel?'模型推演':'物理参考','#e4f3f5',13,'center');
  let pts=Array.from({length:1600},(_,i)=>{let k=(s.i*1600+i)*2;return[xx+scale*obj.x[k]/1200,cy-scale*obj.x[k+1]/1200]});
  for(let j=0;j<1600;j++){
   const show=s.visible&&s.plate!=='OPEN'&&measure>=0&&!!pack.seen[measure][j];
   sphere(g,...pts[j],show?1.5:clamp(side/360,.58,1.24),show?'#e6ffff':'#729da8')
  }
  let buckets=[[],[],[],[]];
  for(let k=0;k<a.length;k++){
   if(ref.f[k]<=128){buckets[0].push(k);continue}
   let real=ref.f[k]<=kk,pred=tr.f[k]<=kk;
   if(!panel){if(real)buckets[1].push(k);continue}
   if(real&&pred){tp++;buckets[1].push(k)}else if(real){fn++;buckets[2].push(k)}else if(pred){fp++;buckets[3].push(k)}
  }
  for(let [j,color]of[dim,mint,red,gold].entries()){
   g.beginPath();for(const k of buckets[j])seg(g,pts[a[k]],pts[b[k]]);
   g.lineWidth=clamp(side/310,.62,1.3);g.strokeStyle=color;g.globalAlpha=j?0.89:0.6;g.stroke();g.globalAlpha=1
  }
  textAt(g,xx,cy+side/2+20,(panel?tp+fp:tp+fn||buckets[1].length)+' 条新增断键',dim,12,'center')
 }
 $('facts').innerHTML=facts([['位置误差',tr.err[s.i].toFixed(5)+' 格',true],['命中 / 漏报 / 误报',tp+' / '+fn+' / '+fp],['这一帧看到的点',measure>=0&&s.plate!=='OPEN'?pack.seen[measure].reduce((a,b)=>a+b,0)+' / 1600':ff===32?'已给起点':'无新读数']])
}


function graph(){
 const [g,w,h]=fit($('plot'));const is2=s.tab===2;
 const series=s.tab===0?[['原模型',pack.d.err,'#087863'],['支撑保护',pack.g.err,'#a76326']]:s.tab===1?[['当前策略',tr.all,'#087863'],['不修正',pack.off.all,'#a76326']]:[['当前策略',tr.err,'#087863'],['不再看',pack.OPEN.err,'#a76326']];
 $('measure').textContent=(s.tab===1?'所有点':s.tab===0?'目标块':'薄板')+'平均位置误差（格）  ·  越低越好';
 const peak=Math.max(...series.flatMap(row=>row[1]),.0001)*1.13;
 const X=i=>48+(w-62)*i/limit,Y=v=>h-21-(h-34)*v/peak;
 g.strokeStyle='#dce6e3';g.lineWidth=1;
 for(const v of [0,peak*.5,peak]){
  g.beginPath();seg(g,[X(0),Y(v)],[X(limit),Y(v)]);g.stroke();textAt(g,39,Y(v)+3,v?v.toFixed(3):'0','#506774',10,'right')
 }
 let ticks=is2?[0,8,16,24,32]:[0,10,20,30,40];
 for(let i of ticks)textAt(g,X(i),h-3,is2?i+32:i*4,'#536c74',10,'center');
 if(s.tab){const stop=is2?16:24;g.fillStyle='rgba(26,80,110,.06)';g.fillRect(X(stop),9,X(limit)-X(stop),h-30);textAt(g,X(stop)+5,23,'停测','#627881',10)}
 for(let [ix,[nm,vals,co]] of series.entries()){
  g.beginPath();g.strokeStyle=co;g.setLineDash(ix?[4,3]:[]);g.lineWidth=1.8;
  vals.forEach((v,i)=>i?g.lineTo(X(i),Y(v)):g.moveTo(X(i),Y(v)));g.stroke();g.setLineDash([]);sphere(g,X(s.i),Y(vals[s.i]),3.5,co)
 }
 g.beginPath();seg(g,[X(s.i),6],[X(s.i),h-18]);g.strokeStyle='#527085';g.lineWidth=1;g.stroke();
 $('measure').innerHTML+='　<span style="color:#087863">━ '+series[0][0]+'</span>　<span style="color:#9a5925">┄ '+series[1][0]+'</span>';
}
function draw(){
 if(s.tab>2)return;
 const [g,w,h]=fit($('scene'));grid(g,w,h);
 $('step').textContent=s.tab===2?'帧 '+(32+s.i)+' / 64':'步 '+s.i*4+' / 160';
 $('time').value=s.i;$('prev').disabled=!s.i;$('next').disabled=s.i>=limit;
 if(s.tab===2)p2(g,w,h);else p3(g,w,h);
 graph()
}
function stop(){cancelAnimationFrame(requestId);s.playing=false;$('play').textContent=s.i===limit?'重播':'播放'}
function jump(i){s.i=clamp(Math.round(i),0,limit);stop();draw()}
function play(){
 if(s.playing){stop();return}
 if(s.i>=limit)s.i=0;s.playing=true;$('play').textContent='暂停';
 let start=performance.now(),init=s.i;
 function run(now){
  let f=Math.min(limit,init+Math.floor((now-start)/145));if(f!==s.i){s.i=f;draw()}
  if(f===limit){stop();return}requestId=requestAnimationFrame(run)
 }draw();requestId=requestAnimationFrame(run)
}
function angle(){s.az=s.tab===1?-.7:-.62;s.el=.48;s.zoom=1}
let drag=null;
$('scene').onpointerdown=e=>{if(s.tab===2)return;drag=[e.clientX,e.clientY,s.az,s.el];$('scene').setPointerCapture(e.pointerId)};
$('scene').onpointermove=e=>{if(!drag)return;s.az=drag[2]+(e.clientX-drag[0])*.011;s.el=clamp(drag[3]+(e.clientY-drag[1])*.009,-1.5,1.5);draw()};
$('scene').onpointerup=$('scene').onpointercancel=$('scene').onlostpointercapture=()=>drag=null;
$('view').onclick=()=>{angle();draw()};
$('plot').onpointerdown=e=>{jump((e.offsetX-48)/($('plot').clientWidth-62)*limit)};
$('time').oninput=e=>jump(+e.target.value);$('play').onclick=play;$('prev').onclick=()=>jump(s.i-1);$('next').onclick=()=>jump(s.i+1);
$('params').onclick=e=>{
 const b=e.target.closest('[data-key]');if(!b)return;
 s[b.dataset.key]=b.dataset.value;loadPhysics()
};
$('params').onchange=e=>{const k=e.target.dataset.tick;if(k){s[k]=e.target.checked;loadPhysics()}};
let goal={sample:'test',piece:0,mode:0,level:1,price:1,pick:-1,agent:'joint'};
const programs=['正撞','弯曲','扭转','正反加载','斜撞','剪切'],stages=['自然延续','反向制动','追加施力'],modes=['轴向移动','横向弯曲','扭转','轴向压缩','端面剪切'];
const desc=k=>programs[Math.floor(k/3)]+' + '+stages[k%3];
function choice(){
 const u=goal,d=DATA.plan[u.sample],q=+u.piece,i=u.mode*4+u.level*2+u.price;
 const costs=d.cost[q][i],best=Math.min(...costs),opt=costs.indexOf(best),pick=d.order[u.agent][q][i],cur=u.pick<0?pick:u.pick;
 let lo=costs.slice().sort((a,b)=>a-b);
 const y=d.response[q][cur],diff=Math.abs(y[u.mode]-(u.level?1.15:.55)),frac=d.fraction[q][cur],fee=frac*(u.price?.4:.1)/.05;
 const left=choose('sample','试件条件',{test:'常规',width:'加长',notch:'切槽',both:'联合留出'},u.sample)+
 choose('piece','外观相同的两个试件',{0:'试件甲',1:'试件乙'},q)+
 choose('mode','希望出现的运动',modes,u.mode)+choose('level','目标幅度（归一化）',{0:'0.55',1:'1.15'},u.level)+
 choose('price','断裂的代价权重',{0:'较轻 0.10',1:'较重 0.40'},u.price)+
 choose('agent','对比哪种策略',{joint:'联合重选',joint_open:'提前选完',roll:'单状态',direct:'直接选优'},u.agent);
 let html='<span>首段</span>'+stages.map(x=>'<span>'+x+'</span>').join('');
 for(let a=0;a<18;a++){
  if(a%3===0)html+='<span>'+programs[a/3]+'</span>';
  const v=costs[a],grade=Math.round(4+lo.indexOf(v)*1.8);
  html+='<button class="'+(a===cur?'chosen':'')+'" aria-pressed="'+(a===cur)+'" data-pick="'+a+'" aria-label="'+desc(a)+'，成本 '+v.toFixed(4)+'" style="--tone:'+(a===opt?'#b1e6d5':'hsl('+(v<lo[9]?165:32)+' 47% '+(v<lo[9]?90+grade*.22:102-grade*.5)+'%)')+'"><strong>'+v.toFixed(4)+'</strong><small>'+(a===pick?'策略 ':'')+(a===opt?'最低':'')+'</small></button>'
 }
 const msg=diff<=.24&&frac<=.05?'运动和断裂两项达标':diff>.24&&frac>.05?'运动和断裂均超限':diff>.24?'没达到运动目标':'损伤超限';
 $('choice').innerHTML='<aside>'+left+'<div class="hint">联合留出同时改变尺寸、内部场、观测和载荷。同一条件的甲、乙外观看起来一样，内部可以不同。</div></aside><div class="matrix"><h2>你选了「'+desc(cur)+'」</h2><p>第 44 步选首段，第 80 步选续段。高亮框是你的选择，策略标记是原实验的选择，最低值来自事后完整比较。</p><div class="mgrid">'+html+'</div><div class="breakdown"><div>所选总成本<strong>'+costs[cur].toFixed(4)+'</strong></div><div>偏离目标<strong>'+diff.toFixed(4)+'</strong></div><div>新增断裂比例<strong>'+(frac*100).toFixed(2)+'%</strong></div></div><div class="hint"><b>'+msg+' · 比同库最低多付 '+(costs[cur]-best).toFixed(4)+'</b>策略选了「'+desc(pick)+'」，成本 '+costs[pick].toFixed(4)+'。选中格的成本由目标偏差 '+diff.toFixed(4)+'、其他运动 '+Math.max(0,costs[cur]-diff-fee).toFixed(4)+' 与损伤 '+fee.toFixed(4)+' 组成。成功要求目标偏差不超过 0.24 且新增断裂不超过 5%。</div></div>'
}
$('choice').onclick=e=>{
 const b=e.target.closest('button');if(!b)return;
 if(b.dataset.pick!==undefined)goal.pick=+b.dataset.pick;
 else if(b.dataset.key){const k=b.dataset.key;goal[k]=['agent','sample'].includes(k)?b.dataset.value:+b.dataset.value;goal.pick=-1}
 let sel=b.dataset.key?'[data-key="'+b.dataset.key+'"][data-value="'+b.dataset.value+'"]':'[data-pick="'+b.dataset.pick+'"]';choice();$('choice').querySelector(sel)?.focus({preventScroll:true})
};
let movie='ref';
function films(){return Array.from($('cinema').querySelectorAll('video'))}
function filmStop(){cancelAnimationFrame(filmTimer);filmActive=false;films().forEach(v=>v.pause());$('filmPlay').textContent=movie==='ref'?'同步播放':'播放'}
function seekMovie(val){
 const t=clamp(val,0,1);$('filmTime').value=Math.round(t*1000);$('pct').textContent=Math.round(t*100)+'%';
 films().forEach(v=>{if(Number.isFinite(v.duration))v.currentTime=Math.min(v.duration-.015,v.duration*t)})
}
function showMovie(){
 filmStop();const ff=movie==='ref';
 $('movieModes').innerHTML=choose('movie','选择上游已有的演示',{ref:'首版 H3 · 三路对照',model:'M3 · 模型断裂回放'},movie);
 const m=ff?[['physon_ref_h264','① 仿真参考运动'],['h3_i2va_only','② H3 · 只给首帧'],['h3_r2va_physon','③ H3 · 带运动参考']]:[['model_closed_loop_motion','QKV 判断断键 · Bullet 推进物体运动']];
 $('cinema').className=ff?'cinema':'cinema solo';
 $('cinema').innerHTML=m.map(([k,n])=>'<figure><figcaption>'+n+'</figcaption><video preload="auto" playsinline muted aria-label="'+n+'"></video></figure>').join('');
 $('filmTime').value=ff?260:550;
 films().forEach((v,i)=>{v.muted=true;v.onloadedmetadata=()=>{if(!filmActive)seekMovie(+$('filmTime').value/1000)};v.src=DATA.cup[m[i][0]]});
 $('filmNotes').innerHTML=ff?'<div><b>先比较外形，再比较时刻。</b> 三路按各自时长的百分比对齐。第一路是仿真参考，第三路用它引导视频模型生成。这里没有把 QKV 预测轨迹当作第一路。</div><div><b>目前只有这组样片。</b> 首版运动峰值在参考的 22%、首帧组的 26%、运动参考组的 36%。两种生成方式的提示词和输入形式也不同，不能单凭画面判定物理精度。</div>':'<div><b>未见的脆性杯样本 036。</b> 橙红色标记与断裂过程有关。模型最终断开 622 条，参考解断开 865 条，两组断键的交并比为 0.5441。</div><div><b>模型知道什么？</b> 这项 M3 评估使用了仿真初态、每条键的临界参数和刚度信息。它与单帧估计初态的后续实验应分开理解。</div>';
}
$('movieModes').onclick=e=>{const b=e.target.closest('button');if(b){movie=b.dataset.value;showMovie();$('movieModes').querySelector('[aria-pressed=true]').focus({preventScroll:true})}};
$('filmTime').oninput=e=>{filmStop();seekMovie(+e.target.value/1000)};
$('filmPlay').onclick=async()=>{
 if(filmActive){filmStop();return}
 let vs=films();if(vs.some(v=>!v.duration||v.error)){$('filmPlay').textContent='等待视频解码';return}
 if(+$('filmTime').value>=990)seekMovie(0);
 let base=vs[0].duration;filmActive=true;
 try{await Promise.all(vs.map(v=>{v.playbackRate=v.duration/base;return v.play()}))}catch{filmStop();return}
 $('filmPlay').textContent='暂停';
 function update(){
  if(!filmActive)return;
  let p=vs[0].currentTime/base;$('pct').textContent=Math.round(p*100)+'%';$('filmTime').value=p*1000;
  if(vs[0].ended||p>=.999){filmStop();return}
  for(let v of vs.slice(1))if(Math.abs(v.currentTime-v.duration*p)>.1&&v.readyState>=3)v.currentTime=v.duration*p;
  filmTimer=requestAnimationFrame(update)
 }update()
};
function tab(to){
 stop();filmStop();s.tab=to;const [,label,title,info0,source]=tabs[to];
 for(const b of $('tabs').children)b.setAttribute('aria-pressed',String(+b.dataset.tab===to));
 $('tag').textContent=label;$('title').textContent=title;$('subtitle').textContent=info0;$('source').textContent=source;
 $('stamp').textContent=to===4?'SE   /   GITEE':'PHYSON   /   REPLAY';
 $('physics').hidden=to>2;$('choice').hidden=to!==3;$('movies').hidden=to!==4;
 if(to<3){s.i=[31,26,32][to];s.ghost=to===1;angle();loadPhysics();stop()}
 else if(to===3)choice();else showMovie();
}
$('tabs').innerHTML=tabs.map(([nm],i)=>'<button data-tab="'+i+'"><small>0'+(i+1)+'</small>'+nm+'</button>').join('');
$('tabs').onclick=e=>{let b=e.target.closest('button');if(b)tab(+b.dataset.tab)};
$('notes').onclick=()=>{stop();filmStop();$('about').showModal()};$('closeNotes').onclick=()=>$('about').close();
window.addEventListener('resize',draw);
document.addEventListener('visibilitychange',()=>{if(document.hidden){stop();filmStop()}});
tab(0);
