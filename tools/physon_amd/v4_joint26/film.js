// The source canvases are the individual labs' live projections from the archived 3D arrays.
(config) => {
 const surface=document.createElement("canvas");
 surface.width=1600;surface.height=900;
 const ctx=surface.getContext("2d",{alpha:false});
 const sources=config.canvas.map(name=>document.getElementById(name));
 if(sources.some(c=>!c||c.tagName!=="CANVAS"))throw Error("Missing live view");
 const {intro,title,note,labels,values,captions,footer}=config;
 const ink="#eaf4f4",teal="#7de5c6",sand="#f3b17c",muted="#aac4cc",line="#24414c";
 const round=(x,y,w,h,r,col)=>{
  ctx.fillStyle=col;ctx.beginPath();ctx.roundRect(x,y,w,h,r);ctx.fill()
 };
 function text(value,x,y,size,col,weight=500,align="left",limit=1500,family="Microsoft YaHei"){
  ctx.font=weight+" "+size+"px '"+family+"','Microsoft YaHei',sans-serif";
  if(ctx.measureText(value).width>limit+1)throw Error("Label overflow "+value+" "+ctx.measureText(value).width);
  ctx.textAlign=align;ctx.fillStyle=col;ctx.fillText(value,x,y)
 }
 function mono(value,x,y,size,col,align="left",width=1500){text(value,x,y,size,col,600,align,width,"Consolas")}
 const body=ctx.createLinearGradient(0,0,1500,675);
 body.addColorStop(0,"#142e3c");body.addColorStop(1,"#0b1a25");
 const labelsTop=215,stageY=238,stageH=366;
 return window.composeFrame=(stage,ratio,clock,progress,currentOrder)=>{
  ctx.fillStyle=body;ctx.fillRect(0,0,1600,900);
  round(50,36,13,24,2,teal);round(67,29,13,31,2,"#4a9e94");
  text("Physon",94,57,29,ink,650);
  mono(intro,238,56,23,teal);
  text("独立展示试件   /   合成三维物理",1550,55,19,muted,500,"right");
  text(title,49,124,46,ink,700);
  text(note,51,165,23,muted);
  const gap=15,n=sources.length,w=(1500-gap*(n-1))/n;
  for(let i=0;i<n;i++){
   const x=50+i*(gap+w),center=x+w/2,c=sources[i];
   const grad=ctx.createRadialGradient(center,410,30,center,405,390);
   grad.addColorStop(0,"#243f50");grad.addColorStop(1,"#0d1e2b");
   round(x,188,w,428,12,grad);
   const color=i===n-1?teal:i===1?sand:ink;
   text(labels[i],x+21,225,23,color,600,"left",w-145);
   const cell=currentOrder&&i!==0?currentOrder:"";
   if(cell)mono(cell,x+w-20,224,21,muted,"right",118);
   const sc=Math.min((w-12)/c.width,(stageH-6)/c.height);
   ctx.drawImage(c,center-c.width*sc/2,stageY+(stageH-c.height*sc)/2,sc*c.width,sc*c.height);
  }
  mono("t = "+String(stage).padStart(3,"0"),51,656,23,ink);
  round(180,642,1152,5,2,line);
  if(ratio>0)round(180,642,1152*ratio,5,2,teal);
  for(const tick of config.ticks){const t=(tick-config.start)/(160-config.start);round(178+t*1152,638,5,13,2,sand)}
  const state=stage<80?"碰撞与损伤":config.action==="free"?"自由演化":stage<112?(config.action==="pulse"?"等待加载":"扭转加载"):"复合加载";
  text(state,1550,654,21,muted,600,"right");
  round(50,682,1500,148,13,"#163541");
  const live=values.map(v=>v.replace("{delta}",currentOrder==="A B"?"0.00":"80.11"));
  for(let i=0;i<3;i++){
   const x=78+i*499;
   if(i>0)round(x-28,704,1,101,0,"#3a555f");
   text(captions[i],x,721,21,muted,500,"left",455);
   text(live[i],x,786,40,i===0?sand:i===2?teal:ink,700,"left",437);
  }
  text(footer,51,870,19,muted,500,"left",1390);
  mono(clock,1548,870,18,muted,"right",147);
  ctx.fillStyle=teal;ctx.fillRect(0,895,Math.round(progress*1600),5);
  return surface.toDataURL("image/jpeg",.96).split(",")[1];
 }
}
