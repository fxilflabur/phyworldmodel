// Offline, isolated browser data/interaction test. Requires playwright-core and CHROME_BIN.
const {chromium}=require("playwright-core");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const assert=require("node:assert/strict");
(async()=>{
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN});
  try {
    let checked=0;
    for(const width of [1280,768,360,320]){
      const page=await browser.newPage({viewport:{width,height:900},colorScheme:width===768?"dark":"light",offline:true});
      const errors=[];
      page.on("pageerror",e=>errors.push(e.message));
      await page.goto(pathToFileURL(path.resolve(__dirname,"../../../docs/P31-review.html")).href);
      await page.waitForSelector("#steps button",{timeout:4000});
      if(process.env.P3_PREVIEW)await page.screenshot({path:path.join(process.env.P3_PREVIEW,"p31-"+width+".png"),fullPage:true});
      let n=await page.evaluate(()=>{
        const d=JSON.parse(document.getElementById("p31-data").textContent);
        const $=id=>document.getElementById(id);
        const n=d.result.arms.length;
        const fits=()=>{
          if(document.documentElement.scrollWidth>window.innerWidth+1)throw Error("page overflow at "+window.innerWidth);
          for(const id of ["models","probes","timings","actions"])if($(id).rows.length!==n)throw Error("model count mismatch");
        };
        let tested=0;
        const change=(id,val)=>{$(id).value=val;$(id).dispatchEvent(new Event("change"))};
        for(const scale of ["relative","absolute"])for(const other of [...$("other").options]){
          change("scale",scale);
          change("other",other.value);
          for(const choice of $("steps").children){
            choice.click();
            if(choice.getAttribute("aria-pressed")!=="true")throw Error("step not selected");
            const j=Number(choice.dataset.h);
            const ref=d.paired.find(v=>v.metric==="pos"&&v.left==="T"&&v.right===d.result.competitor&&v.h===j);
            if(!$("details").textContent.includes((ref.reduction*-100).toFixed(2)))throw Error("paired mismatch");
            if(!$("labels").textContent.includes(other.value+" "))throw Error("overlay mismatch");
            fits();tested++;
          }
        }
        for(const mode of ["graph","eager"]){
          for(const b of [1,32]){
            change("mode",mode);change("batch",b);
            const row=d.timing.find(r=>r.arm==="T"&&r.batch===b&&r.mode===mode);
            if(!$("timeDetail").textContent.includes(row.latency_ratio.toFixed(2)))throw Error("ratio mismatch");
            if(!$("timings").textContent.includes(row.p50_ms.toFixed(3)))throw Error("timing mismatch");
            fits();tested++;
          }
        }
        for(const probe of ["clock","shuffle","truncate"]){
          change("probe",probe);
          const j=d.history.find(r=>r.arm==="T"&&r.h===16&&r.intervention===probe);
          if(!$("probes").textContent.includes(j.mean.toFixed(7)))throw Error("probe mismatch");
          fits();tested++;
        }
        const c=$("series");
        if(c.getContext("2d").getImageData(0,0,c.width,c.height).data.filter((v,i)=>i%4===3&&v>0).length<500)throw Error("blank plot");
        return tested;
      });
      checked+=n;
      assert.deepEqual(errors,[]);
      await page.close();
    }
    console.log("PASS",checked,"interactive report conditions");
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
