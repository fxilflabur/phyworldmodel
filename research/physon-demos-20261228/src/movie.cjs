const {chromium}=require(process.env.PLAYWRIGHT_CORE||'playwright-core'),{spawn}=require('node:child_process'),{once}=require('node:events');
const path=require('node:path'),{pathToFileURL}=require('node:url');
const home=path.resolve(__dirname,'..');
const out=path.join(home,'Physon-32s.mp4');
(async()=>{
 const b=await chromium.launch({channel:'chrome',headless:true});
 const p=await b.newPage({offline:true,viewport:{width:1440,height:990}});
 const ff=spawn('ffmpeg',['-loglevel','error','-y','-f','image2pipe','-framerate','24','-vcodec','mjpeg','-i','-','-an','-c:v','libx264','-threads','5','-pix_fmt','yuv420p','-preset','fast','-crf','15','-movflags','+faststart',out],{stdio:['pipe','ignore','inherit']});
 try{
 await p.goto(pathToFileURL(path.join(home,'Physon-Lab.html')).href);
 await p.evaluate(async()=>{
  tab(4);
  await Promise.all(films().map(v=>v.readyState>=2?Promise.resolve():new Promise(ok=>v.onloadeddata=ok)));
  const cs=document.createElement('canvas');cs.width=1600;cs.height=900;const ctx=cs.getContext('2d',{alpha:false});
  const label=(x,y,v,size,color='#eaf6f6',align='left',bold=500)=>{ctx.font=bold+' '+size+'px "Microsoft YaHei",sans-serif';ctx.fillStyle=color;ctx.textAlign=align;ctx.fillText(v,x,y)};
  const box=(x,y,w,h,color)=>{ctx.fillStyle=color;ctx.fillRect(x,y,w,h)};
  const plots=[['一份内部估计，换两种动作','同一加长试件，分别从正面撞击或施加扭转。红线标出目标块新断开的连接。','正撞  /  从右侧撞入','扭转  /  两端反向施力'],
   ['突然被推一下，模型能察觉吗？','第 50 步有额外扰动。三台相机在第 56 步才看到变化，第 96 步后停止观测。','不看新读数','按图像证据修正'],
   ['四次新观测，能找回多少裂纹？','同一块板在第 32 帧分叉。绿色为正确命中，红色为漏断，黄色为误断。','此后不再观察','第 36、40、44、48 帧补测位置'],
   ['钢球撞杯，运动参考带来了什么？','以下三段来自 Gitee 首版 M4。左侧是仿真参考，右侧两段是视频模型的不同输入方式。']];
  for(let k of ['strike','twist']){
   const v=DATA.action.long[k];
   for(let ky of ['a','b','wire'])getBytes(v,ky);for(let nm of ['t','d'])for(let ky of ['x','f'])getBytes(v[nm],ky)
  }
  let d=DATA.sense.kick;for(let ky of ['a','b','wire'])getBytes(d,ky);for(let nm of ['t','online','off'])for(let ky of ['x','f'])getBytes(d[nm],ky);
  let r=DATA.plate;for(let ky of ['a','b'])getBytes(r,ky);for(let nm of ['reference','OPEN','X_HR'])for(let ky of ['x','f'])getBytes(r[nm],ky);
  function board(z,idx,tx){
   let f=128+idx*4,a=r.a,b=r.b,rt=r.reference;const pts=Array.from({length:1600},(_,i)=>[tx+z.x[(idx*1600+i)*2]/1200*10.35,465-z.x[(idx*1600+i)*2+1]/1200*10.35]);
   for(const q of pts)sphere(ctx,...q,1.73,'#7798a5');
   let sets=[[],[],[],[]];
   for(let k=0;k<a.length;k++){
    if(rt.f[k]<=128)sets[0].push(k);
    else if(rt.f[k]<=f)sets[z.f[k]<=f?1:2].push(k);
    else if(z.f[k]<=f)sets[3].push(k)
   }
   for(let [m,co]of[dim,mint,red,gold].entries()){
    ctx.beginPath();for(let k of sets[m])seg(ctx,pts[a[k]],pts[b[k]]);
    ctx.strokeStyle=co;ctx.lineWidth=1.24;ctx.stroke()
   }
   return sets.map(v=>v.length)
  }
  window.makeFrame=async id=>{
   const page=Math.floor(id/192),lr=id%192,k=clamp((lr-10)/155,0,1),pos=40*k,t=4*Math.floor(pos),idx=Math.floor(k*32);
   box(0,0,1600,900,'#0c222e');
   label(62,54,'PHYSON     /     '+(page<3?'我们的模型回放':'上游视频对照'),20,mint,'left',650);
   label(1538,54,'0'+(page+1)+'   /   04',20,dim,'right',650);
   label(60,115,plots[page][0],43,'#f2f8f7','left',700);label(62,157,plots[page][1],23,'#c6d9df');
   if(page<3){
    box(799,193,1,558,'#294753');
    for(let i=0;i<2;i++){
     const x0=60+i*760;box(x0,195,720,556,'#122e3b');
     label(x0+360,239,plots[page][i+2],25,i?mint:'#c6d9df','center',600);
     if(page<2){
      s.tab=page;s.act=i?'twist':'strike';s.size='long';s.az=-.6+.29*k;s.el=.46-.11*k;s.i=Math.floor(pos);s.fraction=pos;s.strategy='d';s.ghost=page===1;s.core=true;
      pack=page===0?DATA.action.long[s.act]:d;ref=pack.t;
      tr=page===0?pack.d:pack[i?'online':'off'];
      ctx.save();ctx.translate(x0,204);grid(ctx,720,529);const m=p3(ctx,720,529);ctx.restore();
      const result=page===0?'模型新断 '+m.ct+' 条    /    参考新断 '+m.gt+' 条':'平均位置误差   '+tr.all[s.i].toFixed(5)+' 格';
      label(x0+360,716,result,23,'#f0f6f3','center',600)
     }else{
      let counts=board(i?r.X_HR:r.OPEN,idx,x0+360);
      label(x0+360,719,'命中 '+counts[1]+'    /    漏断 '+counts[2]+'    /    误断 '+counts[3],22,'#e2f1ee','center',600)
     }
    }
   }else{
    const vv=films();
    await Promise.all(vv.map(v=>new Promise(ok=>{
     let it=Math.min(v.duration-.026,k*v.duration);
     if(!v.seeking&&Math.abs(it-v.currentTime)<.0002){ok();return}
     v.onseeked=()=>{v.onseeked=null;ok()};v.currentTime=it
    })));
    for(let i=0;i<3;i++){
     const x0=55+i*505;label(x0+239,262,['仿真参考轨迹','H3 · 仅首帧','H3 · 图像与运动参考'][i],24,i===2?mint:dim,'center',650);
     ctx.drawImage(vv[i],x0,301,480,360)
    }
    label(800,730,'首版使用仿真真值轨迹。两种生成方式的输入和提示词不同，外观不能代替物理精度。',22,'#d0e2e6','center')
   }
   let status=[
    '同一份估计分叉后，两条轨迹独立演化。示例只计目标块，不包含撞击体。',
    t<52?'外力将在第 50 步出现，此时只看到之前的观测。':t<56?'外力已经发生，相机还没看到。':t<96?'新证据触发校正。白圈为参考位置。':'停止更新，继续推演到第 160 步。白圈为参考位置。',
    '补测组更接近参考，停测后仍然会漏掉不少新断裂。',
    '上游 M4   /   三路按画面总时长的百分比对齐。'
   ][page];
   label(62,812,status,22,'#c1d9df');label(1538,812,page<2?'第 '+t+' / 160 步':page===2?'第 '+(idx+32)+' / 64 帧':Math.round(100*k)+'%',22,mint,'right',600);
   for(let j=0;j<4;j++){box(62+372*j,853,356,5,'#30505c');box(62+372*j,853,j<page?356:j===page?356*lr/191:0,5,mint)}
   return cs.toDataURL('image/jpeg',.94).split(',')[1]
  }
 });
 for(let j=0;j<768;j++){
  const data=await p.evaluate(i=>window.makeFrame(i),j);
  if(!ff.stdin.write(Buffer.from(data,'base64')))await once(ff.stdin,'drain');
  if(j%192===191)console.log('scene',Math.floor(j/192)+1)
 }
 ff.stdin.end();const [rc]=await once(ff,'close');if(rc!==0)throw Error('encoding error '+rc);
 }finally{if(!ff.stdin.writableEnded)ff.stdin.end();await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
