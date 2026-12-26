// Compare every state with its source values, with networking disabled.
const {chromium}=require("playwright-core");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const assert=require("node:assert/strict");
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN});
 let count=0;
 try{
  for(const width of [1280,768,360,320]){
   const page=await browser.newPage({viewport:{width,height:900},offline:true,colorScheme:width===768?"dark":"light"});
   const errors=[];
   page.on("pageerror",e=>errors.push(e.message));
   await page.goto(pathToFileURL(path.resolve(__dirname,"../../../docs/P3-replication.html")).href);
   assert.deepEqual(errors,[]);
   if(process.env.P32_PREVIEW)await page.screenshot({path:path.join(process.env.P32_PREVIEW,"rep-"+width+".png"),fullPage:true});
   count+=await page.evaluate(()=>{
    const get=id=>document.getElementById(id);
    const values=JSON.parse(get("experiment").textContent);
    let n=0;
    if(get("budgets").rows.length!==9)throw Error("incomplete budgets");
    for(const opt of get("pick").options){
     get("pick").value=opt.value;
     get("pick").dispatchEvent(new Event("change"));
     for(const step of get("moments").children)for(const unit of get("quant").children){
      step.click();unit.click();
      const q=values.pairs.find(t=>t.left===opt.value&&t.metric===unit.dataset.v&&t.h===step.dataset.v);
      if(!get("effect").textContent.includes((q.relative*100).toFixed(2)))throw Error("wrong effect");
      if(!get("absolute").textContent.includes(q.estimate.toFixed(6)))throw Error("absolute mismatch");
      if(get("matrix").children.length!==16||get("actual").rows.length!==5)throw Error("missing values");
      if(!get("ci").textContent.includes((q.primary?q.both_hi975:q.both_hi).toFixed(7)))throw Error("interval mismatch");
      if(document.documentElement.scrollWidth>innerWidth+1||/NaN|undefined|Infinity/.test(document.body.innerText))throw Error("invalid view at "+innerWidth);
      n++;
     }
    }
    return n;
   });
   assert.deepEqual(errors,[]);
   await page.close();
  }
  console.log("PASS",count,"replication interaction checks");
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
