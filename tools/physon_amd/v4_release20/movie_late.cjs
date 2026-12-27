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
 const input=path.join(base,"FT18-20-lab.html"),output=path.join(base,"FT18R-last-exposure.mp4");
 assert(fs.existsSync(input)&&!fs.existsSync(output),"choose a folder with the standalone lab and no previous movie");
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN});
 let encoder=null;
 try{
  const page=await browser.newPage({offline:true});
  await page.goto(pathToFileURL(input).href);
  await page.evaluate(async()=>{
   const cv=document.createElement("canvas");cv.width=1600;cv.height=900;
   const c=cv.getContext("2d",{alpha:false});
   const x=data.secondary.motion.late;
   const label=(x,y,s,n=23,col=ink,b=500,a="left")=>txt(c,x,y,s,n,col,b,a);
   const g=x.runs.terminal,baseline=x.runs.online;
   window.lastShot=(j)=>{
      let t=j<=120?j*80/120:j<220?80+16*(j-120)/100:Math.min(160,96+(j-220)*64/105);
      let idx=Math.floor(t/4),late=t>=96;
      c.fillStyle="#091d2d";c.fillRect(0,0,1600,900);
      label(34,42,"PHYSON    /    FT18R      ·      末次观测",21,mint,700);
      label(1566,42,"非测试演示   /   子步 "+Math.floor(t)+" · 160",21,fog,530,"right");
      label(34,103,"只剩一次相机曝光，还能发现突然的形变吗？",40,ink,750);
      label(34,149,t<=89?"两个观察器接收同一组 RGB-D 图像。前七次观测均未触发运动修正。":late?
       "第 96 子步完成最后一次判断。此后两条轨迹都不再读取图像，独立推进 64 个子步。":
       "已施加局部扰动。观察器收到的上一帧仍是子步 80，下一帧在子步 96 到达。",22,fog);
      const examples=[x.ref,baseline,g];
      examples.forEach((v,i)=>{
       const x0=34+516*i,col=[ice,gold,mint][i];
       label(x0,207,["参考轨迹","FT18  ·  在线门控","FT18R  ·  末次补充"][i],23,col,640);
       if(i&&late)label(x0+497,207,i===1?"关闭  "+pct(baseline.gate[7][1]):"开启  "+pct(x.confidence),19,col,580,"right");
       c.save();c.translate(x0,224);c.beginPath();c.rect(0,0,497,417);c.clip();
       scene(c,497,417,x,v,t/4,-.44+.28*j/360,.68,late&&i?"heat":"plain");c.restore();
       label(x0,674,i?"位置误差  "+fix(v.pos[idx],5):"真实扰动发生在第 89 子步后",20,col,600);
       if(i)label(x0+496,674,"形变  "+fix(v.shape[idx],5),18,fog,510,"right");
      });
      let pos=v=>42+1516*v/160;
      line(c,pos(0),732,pos(160),732,"#355362",5);line(c,pos(0),732,pos(t),732,mint,5);
      for(let time of dates)dot(c,pos(time),732,6,time<=t?mint:fog);
      line(c,pos(89),708,pos(89),750,red,2.3);
      label(pos(89)-9,715,"隐藏扰动",18,red,600,"right");
      label(pos(96),769,"最后一次观测",18,mint,600,"left");
      dot(c,pos(t),732,8,ink);
      label(34,815,late?"目标物元按对齐形变误差着色，红色表示误差偏大。蓝色小块为撞击体。":"颜色表示材料混合比例。几何只在记录帧之间插值，数字按已完成的记录帧显示。",22,ink);
      label(34,864,"同一初态、同一相机输入和同一物理模型。单例用于观察机制，整体效果见独立复核表。",20,fog);
      return cv.toDataURL("image/png").split(",")[1]
   };
  });
  encoder=spawn("ffmpeg",["-nostdin","-hide_banner","-loglevel","error","-n","-f","image2pipe","-framerate","24",
   "-vcodec","png","-i","pipe:0","-an","-c:v","libx264","-threads","4","-preset","fast","-crf","16","-pix_fmt","yuv420p",
   "-movflags","+faststart",output],{stdio:["pipe","ignore","inherit"],windowsHide:true});
  const finish=once(encoder,"close");
  for(let j=0;j<360;j++){
   const frame=Buffer.from(await page.evaluate(i=>window.lastShot(i),j),"base64");
   if(j===330)fs.writeFileSync(path.join(base,"FT18R-late.png"),frame);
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
