// Offline, four widths; verify rendered counts against the actual four prediction arrays.
const {chromium}=require("playwright-core");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const assert=require("node:assert/strict");
(async()=>{
 const root=process.argv[2];
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN});
 let n=0;
 try{
  for(const width of [1280,768,360,320]){
   const page=await browser.newPage({viewport:{width,height:900},offline:true});
   const errors=[];
   page.on("pageerror",e=>errors.push(e.message));
   await page.goto(pathToFileURL(path.resolve(root,"physon-ft-replay.html")).href);
   assert.deepEqual(errors,[]);
   if(process.env.FT_PREVIEW)await page.screenshot({path:path.join(root,"replay-"+width+".png"),fullPage:true});
   n+=await page.evaluate(()=>{
    const get=id=>document.getElementById(id);
    const data=JSON.parse(get("data").textContent);
    let count=0;
    const change=(id,v)=>{get(id).value=v;get(id).dispatchEvent(new Event("change"))};
    for(const option of get("comparison").options){
     change("comparison",option.value);
     const p=data.paths[option.value];
     for(const color of ["loss","event"])for(const amp of [1,4,8]){
      change("color",color);change("amplitude",amp);
      for(const frame of [p.at,40,64]){
       const slider=get("slider");
       slider.value=frame;slider.dispatchEvent(new Event("input"));
       const vals=[...get("fb").querySelectorAll("b")].map(t=>Number(t.textContent.replaceAll(",","")));
       if(frame===64&&(vals[0]!==p.events||vals[1]!== (p.record?0:p.events)))throw Error("event mismatch");
       if(frame===p.at&&(vals[0]||vals[1]))throw Error("initial events");
       if(get("gap").textContent!==p.gap[frame-p.at].toFixed(6))throw Error("distance mismatch");
       if(document.documentElement.scrollWidth>innerWidth+1)throw Error("overflow");
       if(/NaN|undefined|Infinity/.test(document.body.innerText))throw Error("invalid numeric value");
       count++;
      }
     }
    }
    get("prev").click();
    if(+get("slider").value!==63)throw Error("step back");
    get("next").click();
    if(+get("slider").value!==64)throw Error("step ahead");
    const cv=get("cb"),r=cv.getBoundingClientRect(),before=get("point").innerText;
    cv.dispatchEvent(new MouseEvent("click",{clientX:r.x+r.width*.7,clientY:r.y+r.height*.3}));
    if(get("point").innerText===before)throw Error("selection");
    if(cv.getContext("2d").getImageData(0,0,cv.width,cv.height).data.filter((v,i)=>i%4===0&&v>65).length<500)throw Error("blank");
    return count;
   });
   await page.locator("#run").click();
   await page.waitForFunction(()=>Number(document.getElementById("slider").value)>32&&Number(document.getElementById("slider").value)<64);
   await page.locator("#run").click();
   assert.deepEqual(errors,[]);
   await page.close();
  }
  console.log("PASS",n,"replay states plus play/pause, time stepping, particle selection");
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
