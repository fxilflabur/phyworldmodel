'use strict';
const $=id=>document.getElementById(id), D=JSON.parse($('raw').textContent), E=D.tracks;
const modes=[
['三个撞点','同一只杯子，换一个撞点','杯沿和杯腹从左侧撞入，杯把从右侧撞入。三次发射均为 2 米/秒，同一个起点，在计划接触前两步释放。','Cup-1 · Bullet','三处首碰均已核对','杯沿、杯腹和杯把分别击中格点 (−4,0,10)、(−4,0,5)、(6,0,5)。用“同向杯壁”替换第三路，可查看由右向左入射的对照。','不能只怪撞击位置','杯把与杯沿除了撞点不同，入射方向也不同。以下数字只代表这只杯子这一次运行。最大连通块和断裂数量不是同一个指标。'],
['连续撞击','第一击完全一样，第二击撞哪里？','金球先以 1 米/秒撞击杯腹。第 64 步，杯子有 98 条断键，15 条仍相连的键带伤。此后蓝球才进入三条不同路径。','Cup-2 · 已验证共同前段','先拖回 S1，再播放','三条分支在第 64 步及之前的位置、姿态、损伤与断键完全相同。第一颗球已和杯子分离，仍留在世界中。','不再撞，也没有暂停世界','切换“不再撞”，可以看到受过第一次撞击的杯子继续运动。后续又有一条键断开，不能把每个新增断裂都算在第二颗球头上。'],
['清掉旧伤','只清掉尚未断开的连接上的损伤','受损和清零组采用相同的第二次撞击程序。清零组保留第一击造成的断裂、位置和运动，只在分叉后移除剩余损伤与对应的软化。','Cup-2 · 历史消融','不要把数量当作好坏','对比第二次撞杯腹，保留历史和清除历史分别累计断开 320、334 条。切换部位可看到差值有时反向。','这一组能说明什么','历史改变了后续计算。并没有真实陶瓷的对照轨迹，不能据此认定任一分支更符合现实。'],
['存档与恢复','同一份存档，能否从中途继续？','比较连续推进、重复前段和新进程恢复。切换求解器后，各自使用独立的第 64 步存档。','Cup-2','如何核对','在同一时刻逐个比较所有物元的位置和断裂集合。验收要求最大位置差不超过 0.1 毫米且各步断键一致。','求解器的边界','Bullet 的直接恢复与连续运行有偏差。显式求解器把下一步需要的状态全部写入文件，独立进程无需第一击轨迹。'],
['改变速度','撞点不变，换三档速度','同一改进版杯子，同一侧击中杯腹。速度改变后，断裂发生在不同的连接上。','Cup-1 · 速度对照','一只杯子，三个速度','0.75、2.0、2.8 米/秒分别断开 26、155、320 条连接。三次实际首碰都在杯腹。','保持哪些条件','三组都在计划接触前两步释放钢球。轨道引导到接触后会引入额外做功，不能与自由撞击混作一组。'],
['原版复现','不撞杯子，也会出现断裂吗？','左侧按上游模型样片复现，用广角容纳飞散碎片。中间保留原杯初态，把球移远。右侧合并重合点、放到桌面、调高刚度并增加接触和应变保护。','Cup-0 · 复现通过，原版有提前断裂','复现与正确性分开','上游 56 帧位置、损伤、断键和钢球位置逐值一致。但原版第 4 步已有断键，首次检测到接触是在第 15 步。','改进组静置没有断裂','原版不撞仍断 184 条。单独去重仍断 173 条。多项调整后的静置为零，不能把全部差别归功于其中一项。']
];
let page=1,i=47,end=87,physical=true,active=false,idle=0,az=.20,tilt=.40,drag,what='wall',engine='gpu',side=false,panes=[];
function bytes(s){return Uint8Array.from(atob(s),c=>c.charCodeAt(0))}
function u(o,k){if(typeof o[k]==='string')o[k]=new Int16Array(bytes(o[k]).buffer);return o[k]}
function setup(group){
 const [lab,ttl,sub,tag,h,x,h2,y]=modes[page];$('title').textContent=ttl;$('sub').textContent=sub;$('tag').textContent=tag;$('tag').className='badge';
 $('h1').textContent=h;$('h2').textContent=h2;$('info').textContent=x;$('info2').textContent=y;
 const controls=$('extra');controls.innerHTML='';
 function opts(arr,sel,apply){for(let [k,t]of arr){const b=document.createElement('button');b.textContent=t;b.dataset.opt=k;b.setAttribute('aria-pressed',String(k===sel));if(k===sel)b.classList.add('active');b.onclick=()=>{stop();apply(k);setup();draw()};controls.append(b)}}
 function choices(){opts([['wall','杯腹'],['rim','杯沿'],['handle','杯把']],what,t=>what=t)}
 if(page<2){side=group?false:side;opts([['default',page?'撞杯把':'杯把'],['side',page?'不再撞':'同向杯壁']],side?'side':'default',k=>side=k==='side')}
 if(page===2)choices();
 if(page===3){
  opts([['gpu','显式 GPU'],['bl','Blender']],engine,t=>engine=t);choices();
  if(engine==='gpu'){
   $('tag').textContent='独立恢复 5 / 5 通过';$('sub').textContent='圆点代表可保存完整状态的球形物元。蓝球从新方向再次撞击。中间一路跳过第一击，从第 64 步的 41 条断键、87 条带伤活键直接继续。';
   $('h1').textContent='独立恢复，全部记录逐值一致';$('info').textContent='在仅有存档、代码和冻结权重的独立目录重新运行，五种后续的轨迹文件 SHA-256 与连续计算相同。两路共用相同渲染。第三路只清掉活键损伤。';
   $('h2').textContent='精确恢复有范围限制';$('info2').textContent='本组用点质量、弹性连接和球面接触，和方块刚体不是同一套物理。减半时间步后，具体断裂会改变。验证的是计算可恢复性。'
  }else{
   $('tag').textContent='直接恢复 0 / 5 · 未通过';$('tag').classList.add('warn');
   $('sub').textContent='左侧连续计算，中间从头重放，右侧从第 64 步直接恢复。前两路逐值相同，右侧未保留完整的求解历史，起点看似一致仍会逐步偏离。';
   const z=D.notes.restart[what];$('info2').textContent='从存档直接恢复，在选中分支的最终平均位置差为 '+z.final_mean_mm.toFixed(2)+' 毫米，最终有 '+z.final_xor+' 条连接判断不同。最大轨迹差 '+z.trajectory_max_mm.toFixed(2)+' 毫米。'
  }
 }
 let w=what,mark=({wall:'杯腹',rim:'杯沿',handle:'杯把'})[w];
 if(page===0)panes=[['single_rim','杯沿','向右'],['single_wall','杯腹','向右'],side?['single_flank','同向杯壁','向左']:['single_handle','杯把','向左']];
 if(page===1)panes=[['double_rim','再撞杯沿','向右'],['double_wall','再撞杯腹','向右'],side?['double_stop','不再撞','自然延续']:['double_handle','再撞杯把','向左']];
 if(page===2)panes=[['double_'+w,'保留旧伤',mark],['double_'+({wall:'wipe',rim:'wipeR',handle:'wipeH'})[w],'清除活键损伤',mark]];
 if(page===3)panes=engine==='gpu'?[['gpu_live_'+w,'连续计算',mark],['gpu_live_'+w,'从 S1 续算','逐值相同'],['gpu_reset_'+w,'清除活键损伤',mark]]:[['double_'+w,'连续计算',mark],['double_'+w,'重放第一击','逐值相同'],['restore_'+w,'直接恢复','偏差实测']];
 if(page===4)panes=[['single_low','低速','0.75 m/s'],['single_wall','中速','2.00 m/s'],['single_fast','高速','2.80 m/s']];
 if(page===5)panes=[['pilot_original','原版撞击','广角 · 376 点'],['pilot_quiet','原版不撞','376 点'],['single_quiet','调整后不撞','374 点']];
 const grid=$('grid');grid.classList.toggle('two',panes.length===2);
 grid.innerHTML=panes.map(([k,n,l],j)=>'<figure><figcaption>'+n+'<small>'+l+'</small></figcaption><div class="viewport"><img alt="'+n+'实测轨迹"><canvas aria-label="旋转观察'+n+'" hidden></canvas><span class="cap"></span></div><div class="metric"><span><b></b> 条断键</span><span>带伤活键 <strong></strong> 条</span></div></figure>').join('');
 end=page>0&&page<4?87:55;
 $('seek').max=end;i=Math.min(i,end);
 const marks=end===87?[[0,'初态'],[32,'第 64 步 · 存档'],[page===3&&engine==='gpu'?36:40,'第二次接触附近'],[87,'终点']]:[[0,'初态'],[7,'接触附近'],[15,'撞击后'],[55,'终点']];
 $('jump').innerHTML=marks.map(([fr,v])=>'<button data-i="'+fr+'">'+v+'</button>').join('')+'<small>每条轨迹独立计分　/　可拖动时间轴</small>';
 for(const cv of grid.querySelectorAll('canvas')){
  cv.onpointerdown=e=>{drag=[e.clientX,e.clientY,az,tilt];cv.setPointerCapture(e.pointerId)};
  cv.onpointermove=e=>{if(drag){az=drag[2]+(e.clientX-drag[0])*.011;tilt=Math.max(-1.47,Math.min(1.47,drag[3]+(e.clientY-drag[1])*.009));draw()}};
  cv.onpointerup=cv.onlostpointercapture=cv.onpointercancel=()=>drag=null;
 }
}
function scene(k){
 const pre=i<32,at=i===32;
 if(k.startsWith('restore')&&pre)k='double_wall';
 if(k.startsWith('gpu_')&&(pre||at))k='gpu_live_wall';
 const d=E[k],f=i-d.stats.offset/2;
 let img=k;
 if(!D.images[img][f])img=k.startsWith('gpu_')?'gpu_live_wall':'double_wall';
 return {d,f,img:D.images[img][f]}
}
function paint(cv,d,frame){
 const w=cv.clientWidth,h=cv.clientHeight,a=Math.sin(az),b=Math.cos(az),c=Math.sin(tilt),e=Math.cos(tilt),pp=Math.min(2,devicePixelRatio||1);
 if(w<10)return;
 if(cv.width!==Math.round(w*pp)||cv.height!==Math.round(h*pp)){cv.width=Math.round(w*pp);cv.height=Math.round(h*pp)}
 let g=cv.getContext('2d');g.setTransform(pp,0,0,pp,0,0);g.fillStyle='#0d2634';g.fillRect(0,0,w,h);
 const n=d.n,p=u(d,'xyz'),geo=D.geometry[n],x=u(geo,'a'),y=u(geo,'b'),wire=u(geo,'wire'),on=u(d,'f'),scale=Math.min(w/.35,h/.29);
 const mean=[0,0,0];for(let j=0;j<n;j++){const q=(frame*n+j)*3;for(let m=0;m<3;m++)mean[m]+=p[q+m]/n}
 function at(buf,q){const l=scale/10000,X=(buf[q]-mean[0])*l,Y=(buf[q+1]-mean[1])*l,Z=(buf[q+2]-mean[2])*l;return [w*.5+X*b-Y*a,h*.49-Z*e+(X*a+Y*b)*c,(X*a+Y*b)*e+Z*c]}
 const pos=Array.from({length:n},(_,j)=>at(p,(frame*n+j)*3));
 function dot(v,r,color){g.fillStyle=color;g.beginPath();g.arc(v[0],v[1],r,0,6.284);g.fill()}
 g.lineWidth=.8;g.strokeStyle='#55848b';g.beginPath();
 for(const k of wire){if(on[k]<=2*i)continue;g.moveTo(pos[x[k]][0],pos[x[k]][1]);g.lineTo(pos[y[k]][0],pos[y[k]][1])}g.stroke();
 const order=Array.from({length:n},(_,j)=>j).sort((j,k)=>pos[j][2]-pos[k][2]);
 for(const j of order){dot(pos[j],Math.max(1.45,scale*.00284),['#daefef','#41d8c0','#7bc9ff'][geo.part[j]])}
 for(let k=0;k<on.length;k++)if(on[k]<=i*2){
  const l=pos[x[k]],r=pos[y[k]],recent=i*2-on[k]<=6;
  if(recent){g.beginPath();g.moveTo(l[0],l[1]);g.lineTo(r[0],r[1]);g.lineWidth=1.35;g.strokeStyle='#ff6c54';g.stroke()}
  dot([(l[0]+r[0])/2,(l[1]+r[1])/2],recent?2.8:1.45,recent?'#ffc083':'#f36559ac')
 }
 for(const [t,col]of [['a','#f5ac55'],['b','#58aaf6']]){
  if(t==='b'&&i<=32)continue;const pos0=at(u(d,t),frame*3);if(pos0[0]<-100||pos0[0]>w+100)continue;
  g.globalAlpha=.8;dot(pos0,.03*scale,col);g.globalAlpha=1
 }
}
function draw(){
 $('step').textContent='第 '+i*2+' / '+end*2+' 步  ·  '+(i/60).toFixed(3)+' 秒';$('seek').value=i;
 $('home').hidden=physical;$('key').textContent=physical?'金色球 · 首次撞击　蓝色球 · 再次撞击':'拖动任一画面，同步旋转　红点 · 断开　橙线 · 新断';
 panes.forEach(([k],j)=>{
  const {d,f,img}=scene(k),fig=$('grid').children[j],image=fig.querySelector('img'),cv=fig.querySelector('canvas');
  image.hidden=!physical;cv.hidden=physical;
  if(physical)image.src='data:image/webp;base64,'+img;else paint(cv,d,f);
  fig.querySelector('b').textContent=d.stats.fractures[f];fig.querySelector('strong').textContent=d.stats.active[f];
  let t=page===3&&engine==='gpu'?36:40;
  fig.querySelector('.cap').textContent=end===55?'步 '+i*2:(i===32?'S1 已保存':i<32?'共同前段':k==='double_stop'?'自然延续':i<t?'第二球入场':'存档后新断 ＋'+(d.stats.fractures[f]-(engine==='gpu'&&page===3?41:98)));
 });
 $('play').textContent=active?'暂停':i===end?'重播':'播放';
}
function stop(){active=false;cancelAnimationFrame(idle);$('play').textContent=i===end?'重播':'播放'}
function play(){
 if(active){stop();return}active=true;if(i===end)i=0;let k=i,t=performance.now(),fps=+$('speed').value;draw();
 function loop(now){if(!active)return;const target=Math.min(end,k+Math.floor((now-t)*fps/1000));if(target!==i){i=target;draw()}if(i>=end){stop();return}idle=requestAnimationFrame(loop)}
 idle=requestAnimationFrame(loop)
}
function tab(k){stop();page=k;i=[15,44,70,72,19,16][k];side=false;engine='gpu';what='wall';az=.21;tilt=.4;
 for(const b of $('tabs').children){b.classList.toggle('active',+b.dataset.t===k);b.setAttribute('aria-pressed',String(+b.dataset.t===k))}
 setup(true);draw()
}
$('tabs').innerHTML=modes.map((r,k)=>'<button data-t="'+k+'"><small>0'+(k+1)+'</small>'+r[0]+'</button>').join('');
$('tabs').onclick=e=>{let q=e.target.closest('button');if(q)tab(+q.dataset.t)};
$('play').onclick=play;$('speed').onchange=()=>{if(active){stop();play()}};
$('seek').oninput=e=>{stop();i=+e.target.value;draw()};$('jump').onclick=e=>{if(e.target.dataset.i!==undefined){stop();i=+e.target.dataset.i;draw()}};
function display(k){physical=k;$('wire').classList.toggle('active',!k);$('photo').classList.toggle('active',k);draw()}
$('wire').onclick=()=>display(false);$('photo').onclick=()=>display(true);
$('home').onclick=()=>{az=.21;tilt=.4;draw()};
$('download').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([bytes($('pack').textContent)],{type:'application/zip'}));a.download='Cup-S1.zip';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),10000)};
$('about').onclick=()=>{stop();$('details').showModal()};$('close').onclick=()=>$('details').close();
window.addEventListener('resize',draw);document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});tab(1);
