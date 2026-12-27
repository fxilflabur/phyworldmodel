// Render a silent comparison from the independent 3-D traces, with no online services.
const {chromium}=require("playwright-core");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const fs=require("node:fs");
const {spawn}=require("node:child_process");
const {once}=require("node:events");
const assert=require("node:assert/strict");
(async()=>{
 const base=path.resolve(process.argv[2]);
 const input=path.join(base,"FT11-14-lab.html"),output=path.join(base,"FT13-14-observer.mp4");
 assert(fs.existsSync(input)&&!fs.existsSync(output),"choose a folder with the standalone lab and no previous movie");
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN});
 let encoder=null;
 try{
  const page=await browser.newPage({offline:true});
  await page.goto(pathToFileURL(input).href);
  await page.evaluate(async()=>{
   const cv=document.createElement("canvas");cv.width=1600;cv.height=900;
   const c=cv.getContext("2d",{alpha:false});
   const mint="#81ecd0",orange="#ffb764",light="#ebf5fc",muted="#a6c0d2",red="#ff7a5d";
   function text(x,y,s,size=21,color=light,weight=550,align="left"){
    c.font=weight+" "+size+"px 'Microsoft YaHei',system-ui,sans-serif";
    c.textAlign=align;c.fillStyle=color;c.fillText(s,x,y);
   }
   function box(x,y,w,h,r,fill){
    c.beginPath();c.roundRect(x,y,w,h,r);c.fillStyle=fill;c.fill();
   }
   const packets={};
   for(const [k,scene] of Object.entries(film.cases)){
    if(!["ft13","ft14"].includes(k))continue;
    packets[k]=[];
    for(const triple of scene.camera){
     const row=[];
     for(const [color,ranges] of triple){
      const im=new Image();im.src="data:image/png;base64,"+color;await im.decode();
      const z=new Uint16Array(bytes(ranges).buffer);
      const depth=document.createElement("canvas");depth.width=depth.height=192;
      const g=depth.getContext("2d"),map=g.createImageData(192,192);
      for(let i=0;i<z.length;i++){
       const d=z[i]/2048,t=Math.max(0,Math.min(1,(19-d)/14));
       map.data.set(d?[30+t*116,80+t*174,147+t*94,255]:[10,25,37,255],4*i);
      }
      g.putImageData(map,0,0);
      row.push([im,depth]);
     }
     packets[k].push(row);
    }
   }
   function geometry(x,y,w,h,r,ref,cat,t,angle,tilt,z,inner=false,ghost=false){
    c.save();c.translate(x,y);c.beginPath();c.roundRect(0,0,w,h,12);c.clip();
    volume(c,w,h,r,t,angle,tilt,z,ghost,false,film,ref,cat,inner);c.restore();
   }
   window.captureImpact=j=>{
    const hidden=j>=336,key=hidden?"ft14":"ft13",state=film.cases[key],ref=expand(state.ref);
    const f=j%336,t=Math.max(0,Math.min(40,(f-12)/7.20)),clock=Math.floor(t*4+1.e-8),ix=Math.floor(t+1.e-8);
    const snap=film.dates.filter(v=>v<=clock).length-1;
    const meshT=film.dates.includes((ix+1)*4)?ix:t;
    const angle=hidden?-.3+f*.0015:-.05+f*.0011;
    const tilt=hidden ? .18+.27*Math.sin(f*.011):.49+.30*Math.sin(f*.012);
    const cuts=r=>r.first.reduce((n,u)=>n+(u>0&&u<=clock),0);
    c.fillStyle="#09151e";c.fillRect(0,0,1600,900);
    text(34,47,hidden?"PHYSON    /    FT14":"PHYSON    /    FT13",23,mint,760);
    text(300,49,hidden?"只看外表，推断内核和缺键":"三视角观测怎样改变一次撞击",30,light,750);
    text(1566,46,"独立演示   ·   101     /     "+String(clock).padStart(3,"0")+"  子步",22,muted,550,"right");
    if(!hidden){
     [expand(state.paths.open),expand(state.paths.multi)].forEach((r,i)=>{
      const x=28+i*780;
      geometry(x,79,765,448,r,ref,film.cat,meshT,angle,tilt,1.045,false,true);
      text(x+21,115,i?"三视角 Observer 回写":"无新增观测",23,i?mint:light,720);
      text(x+21,144,"位置误差  "+r.error[ix].toFixed(5),18,muted);
      text(x+744,115,"断键  "+cuts(r)+" / "+cuts(ref),21,light,650,"right");
      text(x+744,501,"首次受力  "+(r.hit<=clock?r.hit:"—")+"    /    参考  "+(ref.hit<=clock?ref.hit:"—"),18,muted,500,"right");
     });
    }else{
     const shown=expand(state.paths.joint),p=snap<0?[.25,.25,.25,.25]:shown.posterior[snap];
     const k=snap<0?0:shown.online[snap],choice=expand(shown.branches[k]),cat=film.mask.map(v=>v<0?Math.floor(k/2):v);
     geometry(28,79,744,448,choice,ref,cat,meshT,angle,tilt,1.05);
     geometry(784,79,376,448,choice,ref,cat,meshT,angle,tilt,2.04,true);
     text(50,118,"在线选中的物理分支",22,mint,700);
     text(803,118,"36 个内部物元",21,light,700);
     text(50,151,"新增断键  "+cuts(choice)+" / "+cuts(ref)+"  参考",18,muted);
     box(1172,79,400,448,12,"#132a38");
     text(1195,119,"候选结构概率",23,mint,700);
     p.forEach((v,i)=>{
      const y=177+i*82;
      text(1195,y,labels14[i],20,i===k?mint:light);
      text(1548,y,(100*v).toFixed(1)+"%",20,i===k?mint:light,650,"right");
      box(1195,y+14,352,10,5,"#2b4451");
      if(v>0)box(1195,y+14,352*v,10,5,i===k?mint:"#709bb2");
     });
     text(1195,501,clock<96?"只用当前及此前观测":"参考为材料 1 · 缺键",18,muted);
    }
    for(let i=0;i<3;i++){
     const x=28+i*331;
     text(x+3,571,"相机 0"+(i+1)+"   ·   RGB  /  深度",17,muted,660);
     for(let ch=0;ch<2;ch++){
      const left=x+ch*157;
      box(left,585,153,153,8,"#0d212b");
      if(snap>=0)c.drawImage(packets[key][snap][i][ch],left,585,153,153);
      else text(left+76,668,"等待输入",16,muted,540,"center");
     }
    }
    box(1021,553,551,185,12,"#142a37");
    text(1046,594,clock>96?"观测停止，继续自主推进":snap<0?"从运动先验出发":"最近收到第 "+film.dates[snap]+" 子步的三路图像",22,mint,650);
    const notes=hidden?(clock<24?["碰撞尚未发生，外观相同。","四种结构保持相同先验。"]:clock<68?["表面开始变形，材料证据先出现。","根据当前后验切换独立物理分支。"]:["未显示先前已存在的 49 条缺键。","红线表示推演中新增的断裂。"]):
     (clock<=32?["两侧使用同一份有偏差的初速度。","白色细圆标出数值参考位置。"]:clock<96?["第 32 子步后发生一次未知速度扰动。","只在接收图像时校正位置与速度。"]:["余下的运动由物理模型自行推演。","断键数的分母为当前参考值。"]);
    text(1046,642,notes[0],19,light);text(1046,680,notes[1],19,light);
    text(1046,716,"输入像素来自本次合成相机",16,muted);
    line(c,34,797,1566,797,"#324c5b",5);
    line(c,34,797,34+1532*t/40,797,mint,4);
    for(let v of film.dates)dot(c,34+1532*v/160,797,5,v<=clock?mint:"#688494");
    text(34,776,"开始",15,muted);text(954,776,"停测",16,mint,600,"center");text(1566,776,"结束",15,muted,500,"right");
    dot(c,34+1532*t/40,797,7,light);
    [["#43d7af","材料 0"],[orange,"材料 1"],["#a2c7ff","撞击体"],[red,"新增断键"]].forEach(([col,v],i)=>{
     dot(c,40+i*130,851,7,col);text(56+i*130,858,v,18,muted)
    });
    text(1567,858,"受控合成场景   ·   位置按记录帧插值，数值取已完成的步或帧",17,muted,500,"right");
    return cv.toDataURL("image/png").split(",")[1];
   };
  });
  encoder=spawn("ffmpeg",["-nostdin","-hide_banner","-loglevel","error","-n","-f","image2pipe","-framerate","24",
   "-vcodec","png","-i","pipe:0","-an","-c:v","libx264","-threads","4","-preset","fast","-crf","16","-pix_fmt","yuv420p",
   "-movflags","+faststart",output],{stdio:["pipe","ignore","inherit"],windowsHide:true});
  const finish=once(encoder,"close");
  for(let j=0;j<672;j++){
   const frame=Buffer.from(await page.evaluate(i=>window.captureImpact(i),j),"base64");
   if(j===290||j===450)fs.writeFileSync(path.join(base,j===290?"FT13-observer.png":"FT14-hidden.png"),frame);
   if(!encoder.stdin.write(frame))await once(encoder.stdin,"drain");
  }
  encoder.stdin.end();
  const [code]=await finish;assert.equal(code,0);
  console.log("WROTE",output,fs.statSync(output).size,"bytes");
 }finally{
  if(encoder&&!encoder.stdin.writableEnded)encoder.stdin.end();
  await browser.close();
 }
})().catch(e=>{console.error(e);process.exitCode=1});
