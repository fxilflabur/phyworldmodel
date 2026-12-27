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
 const input=path.join(base,"FT8-10-lab.html"),output=path.join(base,"FT10-impact.mp4");
 assert(fs.existsSync(input)&&!fs.existsSync(output),"choose a folder with the standalone lab and no previous movie");
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN});
 let encoder=null;
 try{
  const page=await browser.newPage({offline:true});
  await page.goto(pathToFileURL(input).href);
  await page.evaluate(()=>{
   const cv=document.createElement("canvas");cv.width=1600;cv.height=900;
   const c=cv.getContext("2d",{alpha:false});
   const labels=["多材料 · 完整模型","均质化","关闭接触","关闭断裂"];
   const notes=["逐步更新材料响应和接触","按均匀材料计算，保留原配色","有重叠也不产生接触力","保留接触，结构键不切断"];
   const methods=["multi","homogeneous","ghost","uncut"].map(k=>pathData(k));
   function text(x,y,s,size,color="#c4d9e3",weight=500,align="left"){
    c.font=weight+" "+size+"px 'Microsoft YaHei',system-ui,sans-serif";
    c.textAlign=align;c.fillStyle=color;c.fillText(s,x,y);
   }
   window.captureImpact=j=>{
    const t=Math.min(40,Math.max(0,(j-12)/7.5)),step=Math.floor(4*t+1e-6),idx=Math.floor(t);
    c.fillStyle="#09141e";c.fillRect(0,0,1600,900);
    text(32,48,"PHYSON    /    FT10",23,"#7be6c7",700);
    text(297,49,"同一次三维撞击，四种推演",31,"#f1f7ff",700);
    text(1562,46,"演示样本 04   ·   种子 101    /    "+String(step).padStart(3,"0")+"  子步",22,"#cde1ec",550,"right");
    for(let m=0;m<4;m++){
     const a=methods[m],x=26+(m%2)*780,y=73+Math.floor(m/2)*370;
     c.save();c.translate(x,y);c.beginPath();c.roundRect(0,0,768,356,14);c.clip();
     const rotation=.105+.33*Math.sin((j/360)*2.08),tip=.055+.29*Math.sin(j/360*2.97);
     const cut=volume(c,768,356,a,t,rotation,tip,1.005,false,false);
     const tone=m===0?"#75f4cf":"#ecf4ff";
     text(22,38,labels[m],23,tone,680);text(22,66,notes[m],15,"#acc2ce");
     text(22,113,"累计断键",16);text(22,151,String(cut),34,cut?"#ff9678":"#ecf5ff",680);
     text(22,204,"接触力",16);text(22,239,a.contact[idx][1].toFixed(2),27,"#ecf5ff",600);
     text(743,287,"平均位置误差",16,"#b9cfdb",500,"right");
     text(743,324,a.error[idx].toFixed(6),26,tone,600,"right");
     c.restore();
    }
    line(c,30,827,1570,827,"#254251",5);line(c,30,827,30+1540*t/40,827,"#6eddba",5);
    dot(c,30+1540*t/40,827,7,"#a6ffe4");
    const desc=[["#4fe3ba","柔性层"],["#ffbf59","硬脆层"],["#a2c7ff","撞击体"],["#ff684c","已断键"]];
    desc.forEach(([col,label],i)=>{dot(c,41+i*127,867,7,col);text(57+i*127,874,label,18)});
    text(1562,874,"合成仿真  ·  三维位置按相邻记录帧插值，力和误差取最近已完成的记录帧",18,"#b5cbd7",500,"right");
    return cv.toDataURL("image/png").split(",")[1];
   };
  });
  encoder=spawn("ffmpeg",["-nostdin","-hide_banner","-loglevel","error","-n","-f","image2pipe","-framerate","24",
   "-vcodec","png","-i","pipe:0","-an","-c:v","libx264","-threads","4","-preset","fast","-crf","16","-pix_fmt","yuv420p",
   "-movflags","+faststart",output],{stdio:["pipe","ignore","inherit"],windowsHide:true});
  const finish=once(encoder,"close");
  for(let j=0;j<360;j++){
   const frame=Buffer.from(await page.evaluate(i=>window.captureImpact(i),j),"base64");
   if(j===230)fs.writeFileSync(path.join(base,"FT10-impact.png"),frame);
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
