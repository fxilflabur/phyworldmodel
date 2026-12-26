// Run with playwright-core and CHROME_BIN. Offline content, no network or service required.
const {chromium}=require("playwright-core");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const assert=require("node:assert/strict");
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN});
 let count=0;
 try{
  for(const width of [1280,768,360,320]){
   const page=await browser.newPage({viewport:{width,height:880},offline:true,colorScheme:width===768?"dark":"light"});
   const errors=[];
   page.on("pageerror",e=>errors.push(e.message));
   await page.goto(pathToFileURL(path.resolve(__dirname,"../../../docs/P3-evidence.html")).href);
   assert.deepEqual(errors,[]);
   if(process.env.P32_PREVIEW)await page.screenshot({path:path.join(process.env.P32_PREVIEW,"proof-"+width+".png"),fullPage:true});
   count+=await page.evaluate(()=>{
    const get=id=>document.getElementById(id);
    const data=JSON.parse(get("proof").textContent);
    const boxes=[...document.querySelectorAll("input")];
    const fits=()=>{
     if(document.documentElement.scrollWidth>innerWidth+1)throw Error("overflow "+innerWidth);
     if(/NaN|undefined|Infinity/.test(document.body.innerText))throw Error("non-finite");
    };
    let n=0;
    for(const btn of get("xmodel").children){
     btn.click();
     for(const hr of get("horizon").children){
      hr.click();
      for(let j=0;j<8;j++){
       for(const checkbox of boxes)if(checkbox.checked!==Boolean(j&Number(checkbox.value)))checkbox.click();
       const a=data.x.find(row=>row.arm===btn.dataset.k&&row.h===hr.dataset.k&&row.path==="switch"+j);
       if(!get("comparison").textContent.includes(a.pos.toFixed(6))||get("bars").children.length!==3)throw Error("wrong counterfactual");
       fits();n++;
      }
     }
    }
    for(const btn of get("origin").children){
     btn.click();
     const x=data.y.find(row=>row.path==="hybrid"&&row.origin===Number(btn.dataset.k));
     if(get("mat").rows.length!==7||!get("mat").textContent.includes(x.pos.toFixed(6)))throw Error("origin mismatch");
     fits();n++;
    }
    for(const btn of get("zmodel").children){
     btn.click();
     const y=data.z.find(row=>row.path==="A4"&&row.arm===btn.dataset.k);
     if(get("cost").rows.length!==(btn.dataset.k==="R"?7:11)||!get("cost").textContent.includes(y.pos.toFixed(6)))throw Error("spatial mismatch");
     fits();n++;
    }
    return n;
   });
   assert.deepEqual(errors,[]);
   await page.close();
  }
  console.log("PASS",count,"linked comparison checks");
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
