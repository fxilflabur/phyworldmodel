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
 const input=path.join(base,"FT15-17-lab.html"),output=path.join(base,"FT15-17-physics.mp4");
 assert(fs.existsSync(input)&&!fs.existsSync(output),"choose a folder with the standalone lab and no previous movie");
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN});
 let encoder=null;
 try{
  const page=await browser.newPage({offline:true});
  await page.goto(pathToFileURL(input).href);
  await page.evaluate(async()=>{
   const cv=document.createElement("canvas");cv.width=1600;cv.height=900;
   const c=cv.getContext("2d",{alpha:false});
   const T=(x,y,s,n=22,col=ink,b=500,a="left")=>txt(c,x,y,s,n,col,b,a);
   function box(x,y,w,h,fn){
    c.save();c.translate(x,y);c.beginPath();c.rect(0,0,w,h);c.clip();fn(w,h);c.restore()
   }
   const headings=[
     "出现未知扰动时，逐物元更新能否追回运动？",
     "没有额外扰动时，观测器能否保持安静？",
     "透过相同的外壳，反推隐藏的材料和缺键",
     "断裂之后，减少错误传力需要付出多少支撑代价？"];
   const desc=[
    "在第 32 子步后改变局部速度。第 44 子步图像首次包含这一影响，之后由门控决定是否校正。",
    "同一内核，同一撞击初态。此次没有局部突变，持续更新仍会把测量偏差写入物理状态。",
    "三个方向分别低幅加载并复位。只读取表面响应，估计 36 个材料比例与 227 条候选连接。",
    "只给位置观测的二维试件。红线代表真断键处仍有力通过，橙线代表真存活键受到削弱。"];
   const conclusions=[
    "独立复核   /   受扰组停测后的局部形变误差降低 47.84%　·　相对不更新",
    "独立复核   /   无扰组末帧位置误差降低 57.48%　·　相对原无条件更新",
    "首轮同分布   /   相对训练先验，材料均方误差下降 92.44%　·　缺键 F1 为 0.9099",
    "独立复核   /   纯位置组的末次错误力下降 5.63%　·　末次支撑损失增加 2.83%"];
   window.physics17=(i)=>{
    let chapter=Math.floor(i/216),f=i%216,u=f/215,r=cl((f-12)/165,0,1);
    let t=r*40,j=Math.floor(t);
    c.fillStyle="#071a28";c.fillRect(0,0,1600,900);
    T(40,46,"PHYSON   /   0.4      ·      "+["FT15R   有扰动","FT15R   无扰动","FT16   内核反演","FT17R   错误传力"][chapter],21,mint,690);
    T(1560,46,"独立演示  ·  0"+(chapter+1)+"  /  04",21,fog,560,"right");
    T(40,108,headings[chapter],42,ink,720);
    T(40,153,desc[chapter],23,fog,500);
    if(chapter<2){
     let s=D.cases[chapter===0?"flex":"quiet"],first=chapter===0?s.runs.off:s.runs.local,y=s.runs.trust;
     let models=[s.ref,first,y],labels=["参考轨迹",chapter===0?"不更新":"原无条件更新","Transformer 门控"];
     let rails=[ice,gold,mint];
     models.forEach((model,k)=>{
      const x=40+k*512;T(x,206,labels[k],24,rails[k],650);
      if(k===2)T(x+494,206,j<11?"判断前":y.gate>.5?"开启":"关闭",20,rails[k],650,"right");
      let num;box(x,223,496,404,(w,h)=>{num=volume(c,w,h,s,model,t,-.39+.48*u,.59+.17*Math.cos(u*3.14),false)});
      const lab=k===0?"新增断键  "+num:("位置误差  "+fix(model.pos[j],5));
      T(x,665,lab,22,rails[k],630);
      T(x+495,665,k===0?(j>=24?"自主推演段":"观测段"):"形变  "+fix(model.shape[j],5),19,fog,520,"right")
     });
     T(40,716,"子步 "+String(j*4).padStart(3,"0")+" / 160",19,ink,560);
     const xp=a=>245+1313*a/160;line(c,245,709,1558,709,"#2b4957",4);line(c,245,709,xp(4*t),709,mint,4);
     for(let d of [8,20,32,44,56,68,80,96])dot(c,xp(d),709,6,4*t>=d?mint:"#7395a5");
     dot(c,xp(4*t),709,8,ink);
     T(xp(44),743,"首次判定",18,ice,500,"center");T(xp(96),743,"停测",18,mint,500,"center");
    }else if(chapter===2){
     let key=f<108?"A":"B",case16=D.materials[key],b=f%108/108,id=Math.floor(36*b);
     for(let a=0;a<2;a++){
      let x=40+770*a,field=a?case16.observed:case16.real;
      T(x,206,(a?"反演结果":"内部真值")+"   /   试件 "+key,24,a?mint:gold,610);
      let n;box(x,223,750,406,(w,h)=>{n=material(c,w,h,case16,a,id,.48+u*1.65,.64,true)});
      T(x,665,"物元 "+(id+1)+"    材料比例 "+fix(field[id],4),21,a?mint:gold,600);
      T(x+748,665,"初始缺键  "+n+" / 227",21,fog,500,"right");
     }
     box(36,670,1528,76,(w,h)=>plot(c,w,h,[[case16.real,gold],[case16.observed,mint]],id,35));
    }else{
     let k=cl((f-8)/173,0,1)*63,j=Math.floor(k),p=D.sheet.X,loss=f>=108;
     for(let a=0;a<2;a++){
      let x=40+770*a,y=a?p.recheck:p.LATCH;
      T(x,206,a?"受力预算 · 复核":"基线 · LATCH",24,a?mint:gold,650);
      T(x+746,206,loss?"支撑损失":"错误传力",21,loss?gold:red,600,"right");
      box(x,223,750,403,(w,h)=>plate(c,w,h,y,k,loss));
      T(x,662,"错误力   "+fix(y.drag[j],2),23,red,640);
      T(x+748,662,"支撑损失   "+fix(y.loss[j],2),23,gold,600,"right")
     }
     let fld=loss?"loss":"drag";T(40,722,"子步 "+(j+192)+" / 255",19,ink,560);
     box(245,665,1315,78,(w,h)=>plot(c,w,h,[[p.LATCH[fld],gold],[p.recheck[fld],mint]],k,63));
    }
    line(c,40,766,1560,766,"#294552",1);
    T(40,813,conclusions[chapter],26,mint,650);
    let notes=["帧间仅做显示插值，指标取已记录的物理状态。图中红叉标记部分新增断键。","压力条件下仍会误开。该演示只代表同一内核的两个后续。","连线按三维内核坐标绘制。红叉表示缺失连接，白圈为当前物元。","仅绘制贡献最高的 100 条键，数值汇总全部连接。压力组的支撑损失仍超限。"];
    T(40,861,notes[chapter],19,fog);T(1560,861,"受控仿真   /   非实拍",19,fog,540,"right");
    return cv.toDataURL("image/png").split(",")[1]
   };
  });
  encoder=spawn("ffmpeg",["-nostdin","-hide_banner","-loglevel","error","-n","-f","image2pipe","-framerate","24",
   "-vcodec","png","-i","pipe:0","-an","-c:v","libx264","-threads","4","-preset","fast","-crf","16","-pix_fmt","yuv420p",
   "-movflags","+faststart",output],{stdio:["pipe","ignore","inherit"],windowsHide:true});
  const finish=once(encoder,"close");
  for(let j=0;j<864;j++){
   const frame=Buffer.from(await page.evaluate(i=>window.physics17(i),j),"base64");
   if(j%216===180)fs.writeFileSync(path.join(base,"FT"+["15R-impact","15R-quiet","16-core","17R-force"][Math.floor(j/216)]+".png"),frame);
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
