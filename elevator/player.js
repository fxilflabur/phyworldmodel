'use strict';
(()=>{
 const el=id=>document.getElementById(id), v=el('film'), select=el('jump'), speed=el('speed'), buttons=[...document.querySelectorAll('[data-kind]')];
 const data=JSON.parse(el('data').textContent), chapters=[...select.options].map(o=>+o.value);
 let current=0,kind='h3',epoch=0,queued=null,raf=0,last=-1;
 const clamp=f=>Math.max(0,Math.min(899,Math.round(f)));
 function display(f){
   current=clamp(f);
   if(last===current)return;
   last=current;
   const [cab,t,broken,minz,count,source]=data[current];
   el('marker').textContent='F'+String(current).padStart(3,'0')+'　'+(current/30).toFixed(2).padStart(5,'0')+' / 30.00 s';
   el('reading').textContent=(cab?'舱内':'外景')+'模型 '+(+t).toFixed(2)+' s　'+(cab?'侧壁外 '+count+' / 110 件':'累计断键 '+broken+' / 292　最低点 '+(+minz).toFixed(3)+' m')+'　·　H3 控制帧 F'+source;
   select.selectedIndex=chapters.reduce((pick,x,i)=>current>=x?i:pick,0);
 }
 function update(){if(!v.seeking&&queued===null)display(Math.floor(v.currentTime*30+.0005))}
 function go(f,to=kind,keep=false){
   const target=clamp(f),old=kind,key=++epoch,run=keep&&!v.paused;
   queued=target;v.pause();display(target);
   kind=to;
   const url='media/'+to+'.mp4';
   el('direct').href=url;v.classList.toggle('stack',to==='pair');
   buttons.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.kind===to)));
   const seek=()=>{if(key!==epoch)return;queued=null;v.currentTime=(target+.12)/30;v.playbackRate=+speed.value;if(run)v.play().catch(()=>{})};
   v.onloadedmetadata=null;
   if(old!==to||v.readyState<1){v.onloadedmetadata=seek;v.removeAttribute('poster');v.src=url;v.load()}else seek();
 }
 v.addEventListener('timeupdate',update);v.addEventListener('seeked',update);
 v.addEventListener('play',()=>{cancelAnimationFrame(raf);function step(){update();if(!v.paused)raf=requestAnimationFrame(step)}step()});
 v.addEventListener('error',()=>{el('reading').textContent='未能载入影片。请用“打开 MP4”查看，离线阅读请保留 media 目录。'});
 buttons.forEach(b=>b.onclick=()=>go(current,b.dataset.kind,true));
 document.querySelectorAll('[data-frame]').forEach(b=>b.onclick=()=>{go(+b.dataset.frame,b.dataset.view||'clay');el('watch').scrollIntoView({behavior:'instant',block:'center'})});
 select.onchange=()=>go(+select.value);
 speed.onchange=()=>v.playbackRate=+speed.value;
 el('ahead').onclick=()=>go(current+1);el('back').onclick=()=>go(current-1);
})();
