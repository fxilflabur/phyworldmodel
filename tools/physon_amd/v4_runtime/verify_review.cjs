// Run the actual offline report, verify all controls against its embedded records.
const {chromium}=require("playwright-core");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const assert=require("node:assert/strict");
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN});
 const root=process.argv[2];
 const html=pathToFileURL(path.resolve(__dirname,"../../../docs/FT-review.html")).href;
 let n=0;
 try{
  for(const [width,scheme] of [[1280,"light"],[1024,"dark"],[768,"light"],[620,"light"],[400,"dark"],[360,"light"],[320,"light"]]){
   const page=await browser.newPage({viewport:{width,height:1000},colorScheme:scheme,offline:true});
   const errors=[];page.on("pageerror",e=>errors.push(e.message));
   await page.goto(html);
   assert.deepEqual(errors,[]);
   assert.match(await page.locator("#relative").textContent(),/6.49%/);
   if(root&&process.env.FT_PREVIEW)await page.screenshot({path:path.join(root,"review-"+width+".png"),fullPage:true});
   const done=await page.evaluate(()=>{
    const source=JSON.parse(document.getElementById("source").textContent);
    const id=k=>document.getElementById(k),press=(type,v)=>document.querySelector("[data-"+type+"='"+v+"']").click();
    const choose=(k,v)=>{const e=id(k);e.value=v;e.dispatchEvent(new Event("change"))};
    function verify(label){
     if(document.documentElement.scrollWidth>innerWidth+1)throw Error("horizontal overflow "+innerWidth+" "+label);
     for(const e of document.querySelectorAll("table,select,button,.barname,.kpi,.sub")){
      if(!e.offsetWidth)continue;
      if(e.scrollWidth>e.clientWidth+2)throw Error("overflow "+label+" "+innerWidth+" "+e.outerHTML.slice(0,96));
     }
     if(/NaN|undefined|Infinity/.test(document.body.innerText))throw Error("invalid number "+label);
    }
    let count=0,picked=0;
    for(const group of ["nominal","stress"]){
     choose("panel",group);
     for(const o of ["19","32"]){
      press("at",o);
      for(const t of [...id("other").options]){
       choose("other",t.value);
       const k=[group,o,t.value].join("/"),q=source.cuts[k];
       if(+id("relative").innerText.replace("−","-").replace("%","")!==+(q.change*100).toFixed(2))throw Error("wrong percentage "+k);
       const seeds=[...id("seeds").children];
       if(seeds.length!==q.s)throw Error("mismatched seeds");
       seeds.forEach((b,i)=>{
        b.click();const detail=id("seedDetail").innerText;
        if(!detail.includes(q.other.pos[i].toFixed(6))||!detail.includes(q.ft.pos[i].toFixed(6)))throw Error("wrong seed data");
        picked++;
       });
       const values=[...id("trace").rows];
       if(!values.every((r,i)=>r.cells[2].textContent===q.ft.values[i].toFixed([2,4].includes(i)?4:6)))throw Error("mismatched metrics");
       verify(k);count++;
      }
     }
    }
    if(count!==29)throw Error("not all comparisons available");
    press("view","evidence");
    for(const k of ["sensor","motion"]){
     choose("hiddenStage",k);verify(k);
     const vals=Object.values(source.hidden[k]);
     if(id("hiddenRows").children.length!==vals.length)throw Error(k);
     for(const [i,row] of [...id("hiddenRows").rows].entries())if(row.cells[3].innerText!==vals[i].f1.toFixed(4))throw Error("F1 mismatch");
    }
    press("view","speed");
    for(const [k,vals] of Object.entries(source.perf)){
     const [t,b,o]=k.split("/");choose("version",t+"/"+b);choose("speedAt",o);verify(k);
     if(id("perf").rows[2].cells[1].textContent!==vals.fast.median.toFixed(3))throw Error(k);
    }
    press("view","process");
    for(const li of id("stages").children){
     li.firstChild.click();verify("process");
     if(id("stageInfo").firstChild.innerText!==li.querySelector("strong").innerText)throw Error("stage info did not update");
    }
    return [count,picked];
   });
   if(process.env.FT_PREVIEW&&root&&[1280,320].includes(width)){
    for(const k of ["process","evidence","speed"]){
     await page.locator("[data-view="+k+"]").click();
     await page.screenshot({path:path.join(root,"review-"+k+"-"+width+".png"),fullPage:true});
    }
   }
   await page.locator("[data-view=quality]").click();
   await page.locator("[data-at='32']").click();
   assert.equal(await page.locator("#quality").isVisible(),true);
   assert.deepEqual(errors,[]);n+=done[1];
   console.log("PASS",width,scheme,done);
   await page.close();
  }
  console.log("PASS",n,"seed selections, 7 widths, all four sections");
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
