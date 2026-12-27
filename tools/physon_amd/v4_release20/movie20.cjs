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
 const input=path.join(base,"FT18-20-lab.html"),output=path.join(base,"FT18-20-physics.mp4");
 assert(fs.existsSync(input)&&!fs.existsSync(output),"choose a folder with the standalone lab and no previous movie");
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN});
 let encoder=null;
 try{
  const page=await browser.newPage({offline:true});
  await page.goto(pathToFileURL(input).href);
  await page.evaluate(async()=>{
   const cv=document.createElement("canvas");cv.width=1600;cv.height=900;
   const c=cv.getContext("2d",{alpha:false});
   const text=(x,y,s,n=22,col=ink,b=500,a="left")=>txt(c,x,y,s,n,col,b,a);
   const panel=(x,y,w,h,fn)=>{c.save();c.translate(x,y);c.beginPath();c.rect(0,0,w,h);c.clip();fn(w,h);c.restore()};
   const rows=[
      ["FT18   未知扰动","什么时候该相信相机？","子步 50 后才改变局部速度。系统不知道扰动时刻，只能根据连续到达的图像判断。"],
      ["FT19   状态复用","一次探测，三个不同后续","加长试件的 54 个内部物元与 365 条候选连接只估计一次。三条轨迹各自从原状态出发。"],
      ["FT19   切除外壳","去掉外壳的一部分，还能用原来的内核吗？","先探测完整试件，再切掉一条外壳。内部坐标和连接身份保留，没有再次探测。"],
      ["FT20-V   三维断裂","怎样降低真断键处残留的力？","直接推进与受保护分支使用同一个估计。红色显示错误传力，橙色显示有效支撑损失。"],
      ["FT20-P   逐构型保护","多少个试件能够同时达标？","每个点对应一个构型。相对 LATCH，要求末次错误力下降至少 5%，且支撑损失增幅不超过 5%。"]
   ];
   const notes=[
      "联合压力下，原固定开关的无扰误开率为 96.83%，在线判断降至 4.79%。",
      "未见长度 · 侧撞、扭转、交变加载和切口撞击平均位置误差比训练先验低 70.75%。",
      "未见长度 · 切除外壳后的撞击位置误差相对训练先验降低 75.51%。",
      "未见长度加切口 · 错误力积分降低 17.25%，实际平均支撑损失增加 2.30%。",
      "X 双达标率上升 10.74 个百分点。XB 上升 8.40 个百分点，未达到 10 个百分点目标。"
   ];
   window.phys20=(i)=>{
    let chapter=Math.floor(i/216),j=i%216,t=j/215,r=cl((j-14)/168,0,1),f=40*r,m=Math.floor(f);
    c.fillStyle="#081b2b";c.fillRect(0,0,1600,900);
    let top=rows[chapter];
    text(36,46,"PHYSON    /    0.4      ·      "+top[0],21,mint,690);
    text(1564,46,"首轮实验   /   0"+(chapter+1)+"  OF  05",20,fog,540,"right");
    text(36,108,top[1],41,ink,720);text(36,153,top[2],23,fog,500);
    function frames(cases){
      const w=cases.length===2?754:496;
      cases.forEach(([label,g,record,myClock,subtitle,col,mode,account,num],index)=>{
       let x=36+(w+19)*index;
       text(x,210,label,24,col,640);
       panel(x,230,w,390,(w,h)=>scene(c,w,h,g,record,myClock,-.58+.51*t,.63+.1*Math.sin(t*3),mode||"plain",account||null,num||0));
       text(x,658,subtitle,20,col,590)
      })
    }
    function progress(u,v=160,initial=0){
      const at=x=>256+1300*(x-initial)/(v-initial);
      line(c,256,721,1556,721,"#2e4959",4);line(c,256,721,at(u),721,mint,4);
      text(36,730,"子步 "+Math.floor(u)+" / "+v,20,ink,590);
      if(!initial)for(let a of dates)dot(c,at(a),721,5,a<=u?mint:fog);
      dot(c,at(u),721,8,ink)
    }
    if(chapter===0){
      let g=D.motion.kick,u=g.runs.online,z=g.runs.fixed;
      let index=dates.reduce((n,x,j)=>x<=f*4?j:n,-1);
      let stat=index<0?"等待观测":(u.gate[index][0]?"已打开  ":"未打开  ")+pct(u.gate[index][1]);
      frames([["参考轨迹",g,g.ref,f,"独立演示  ·  受扰后继续撞击",ice],
       ["固定时刻判断",g,z,f,"位置误差   "+fix(z.pos[m],5),gold],
       ["在线门控   /   "+stat,g,u,f,"位置误差   "+fix(u.pos[m],5),mint]]);
      progress(f*4);
      text(662,704,"隐藏扰动",17,red,570,"right");line(c,662,709,662,737,red,2);
      text(715,752,"第 56 步检出",17,mint,570,"left");text(1036,704,"第 96 步停测",17,mint,570,"center")
    }else if(chapter===1){
      let t0=D.geometry.long;
      frames(["side","twist","cycle"].map((name,k)=>{
       let g=t0.actions[name],q=g.direct;
       return [labels[name],g,q,f,"形变误差   "+fix(q.shape[m],5),[ice,mint,gold][k]]
      }));
      text(36,699,"冻结状态   "+t0.tag.slice(0,20)+"    /    同一个内核，分别施加三种已知动作",18,fog);
      progress(f*4)
    }else if(chapter===2){
      const g=D.geometry.long.actions.notch;
      const hidden=j<57;
      frames([["真实内核   /   参考推演",g,g.ref,f,hidden?"红叉标记初始缺键":"去掉 5 个外壳物元，保留 231 个物元",ice,hidden?"inside":"plain"],
        ["冻结估计   /   预测推演",g,g.direct,f,"位置误差   "+fix(g.direct.pos[m],5)+"     形变   "+fix(g.direct.shape[m],5),mint,hidden?"inside":"plain"]]);
      progress(f*4)
    }else if(chapter===3){
      let g=D.geometry.long.actions.notch,idx=Math.floor(r*63),slot=(96+63*r)/4;
      let mode=j<131?"bad":"weak";
      frames(["direct","guarded"].map((name,index)=>{
       let v=g[name+"Forces"];
       return [index?"按风险分配":"原始推进",g,g[name],slot,"累计错误力积分  "+fix(v.pulse[idx],3)+"       支撑损失  "+fix(v.lost[idx],2),index?mint:gold,mode,v,idx]
      }));
      text(36,699,"单个独立演示  /  "+(mode==="bad"?"真断键上的错误传力":"真存活键的支撑损失")+"  ·  只高亮贡献最大的 30 条，数字使用全部靶体结构键",18,fog);
      progress(96+r*63,159,96)
    }else{
      let n=Math.floor(cl((j-4)/155,0,1)*512);
      for(let h=0;h<2;h++){
       let key=h?"XB":"X",x=36+774*h,offset=22;
       text(x,205,h?"XB    位置和部分键":"X    仅观测位置",23,h?ice:mint,650);
       panel(x,222,752,419,(w,h)=>{
        bg(c,w,h);
        const sx=a=>59+cl((a+10)/35,0,1)*(w-88),sy=b=>h-53-cl((b+30)/68,0,1)*(h-98);
        c.fillStyle="#28534c";c.fillRect(sx(5),sy(5),sx(25)-sx(5),sy(-30)-sy(5));
        for(let x=-10;x<=25;x+=5){line(c,sx(x),sy(-30),sx(x),sy(38),"#46607099");text(sx(x),h-32,x+"",15,fog,500,"center")}
        for(let y=-30;y<=30;y+=10){line(c,sx(-10),sy(y),sx(25),sy(y),"#46607099");text(50,sy(y)+4,y+"",15,fog,500,"right")}
        line(c,sx(5),sy(-30),sx(5),sy(38),mint,1.8);line(c,sx(-10),sy(5),sx(25),sy(5),mint,1.8);
        text(15,26,"支撑损失变化 %",17,fog);text(w-19,h-9,"错误力降幅 %",17,fog,550,"right");
        let count=0;
        for(let [f,l,,ok] of data.scatter.main[key+"_new"].slice(0,n)){
          dot(c,sx(f),sy(l),3.9,ok?"#79edd1c0":l>5?"#ff8a6acc":"#8aabdabf");
          count+=ok
        }
        text(w-28,28,"同时达标 "+count+" / "+n,20,mint,640,"right");
       });
       const a=S.P.main[key+"_prev"],b=S.P.main[key+"_new"];
       text(x,682,"双达标   "+a.joint_n+" → "+b.joint_n+"     支撑超限   "+a.over_n+" → "+b.over_n,22,h?ice:mint,620);
      }
      text(36,732,"绿色  ·  两项都达标       橙色  ·  支撑超限       蓝色  ·  错误力改善不足      /      固定坐标轴，个别极端值显示在边缘",19,fog)
    }
    line(c,36,775,1564,775,"#315062",1);
    text(36,818,notes[chapter],25,mint,630);
    text(36,866,chapter===4?"独立统计  ·  每例先取八种子均值。第一轮判断独立留存。":"画面来自非测试演示，帧间几何插值。下方结论来自独立正式面板。",19,fog);
    text(1564,866,"受控合成物理  /  无音轨",19,fog,520,"right");
    return cv.toDataURL("image/png").split(",")[1]
   };
  });
  encoder=spawn("ffmpeg",["-nostdin","-hide_banner","-loglevel","error","-n","-f","image2pipe","-framerate","24",
   "-vcodec","png","-i","pipe:0","-an","-c:v","libx264","-threads","4","-preset","fast","-crf","16","-pix_fmt","yuv420p",
   "-movflags","+faststart",output],{stdio:["pipe","ignore","inherit"],windowsHide:true});
  const finish=once(encoder,"close");
  for(let j=0;j<1080;j++){
   const frame=Buffer.from(await page.evaluate(i=>window.phys20(i),j),"base64");
   if(j%216===180)fs.writeFileSync(path.join(base,"FT"+["18-alarm","19-actions","19-notch","20-volume","20-plate"][Math.floor(j/216)]+".png"),frame);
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
