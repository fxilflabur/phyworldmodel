// Run with playwright-core and CHROME_BIN. The document needs no network.
const {chromium}=require("playwright-core");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const assert=require("node:assert/strict");
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN});
 try{
  let total=0;
  for(const width of [1280,768,360,320]){
   const page=await browser.newPage({viewport:{width,height:900},offline:true,colorScheme:width===768?"dark":"light"});
   const errors=[];
   page.on("pageerror",e=>errors.push(e.message));
   await page.goto(pathToFileURL(path.resolve(__dirname,"../../../docs/P32-review.html")).href);
   assert.deepEqual(errors,[]);
   if(process.env.P32_PREVIEW)await page.screenshot({path:path.join(process.env.P32_PREVIEW,"p32-"+width+".png"),fullPage:true});
   total+=await page.evaluate(()=>{
    const $=id=>document.getElementById(id);
    const data=JSON.parse($("p32-data").textContent);
    let cases=0;
    for(const b of $("arms").children){
     b.click();
     const a=b.dataset.a;
     if(b.getAttribute("aria-pressed")!=="true"||!$("panelTitle").textContent.startsWith(a))throw Error("wrong arm");
     for(const [t,n] of [["phaseRows",6],["modelRows",3],["secondary",7]])if($(t).rows.length!==n)throw Error("missing rows "+t);
     const p=data.paired.find(k=>k.arm===a&&k.h==="after16"&&k.left==="write"&&k.right==="record");
     const end=data.metrics.find(k=>k.arm===a&&k.branch==="write"&&k.h==="end");
     if(!$("phaseRows").textContent.includes((100*p.relative).toFixed(2))||!$("fine").textContent.includes(end.f1.toFixed(4)))throw Error("incorrect metrics");
     for(const mode of ["pos","diff","vel","count"]){
      $("metric").value=mode;
      $("metric").dispatchEvent(new Event("change"));
      for(const j of [20,31,46,64]){
       $("slider").value=j;
       $("slider").dispatchEvent(new Event("input"));
       const s=data.timeline.find(k=>k.arm===a&&k.frame===j);
       const expected=mode==="count"?s.write_pred.toFixed(1):s[mode==="vel"?"write_vel":"write_pos"].toFixed(6);
       if(!$("atFrame").textContent.includes(expected)||!$("frameNo").textContent.includes(j))throw Error("readout mismatch");
       if(document.documentElement.scrollWidth>innerWidth+1)throw Error("page overflow at "+innerWidth);
       cases++;
      }
      const c=$("track");
      const pixels=c.getContext("2d").getImageData(0,0,c.width,c.height).data;
      if(pixels.filter((k,i)=>i%4===3&&k>0).length<500)throw Error("empty canvas");
     }
    }
    return cases;
   });
   assert.deepEqual(errors,[]);
   await page.close();
  }
  console.log("PASS",total,"offline P3.2 conditions");
 }finally{await browser.close();}
})().catch(err=>{console.error(err);process.exitCode=1});
