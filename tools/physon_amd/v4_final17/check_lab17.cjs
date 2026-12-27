// Offline UI regression checks for both deliverables.
const {chromium}=require("playwright-core");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const assert=require("node:assert/strict");
(async()=>{
 const folder=process.argv[2],capture=!!process.env.FT_PREVIEW;
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN});
 try{
  for(const demo of folder?[true,false]:[false]){
   const target=demo?path.resolve(folder,"FT15-17-lab.html"):path.resolve(__dirname,"../../../docs/FT15-17-review.html");
   const p=await browser.newPage({viewport:{width:1360,height:1120},offline:true});
   p.setDefaultTimeout(5000);
   let errors=[];
   p.on("pageerror",e=>errors.push(e.message));
   p.on("request",r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
   await p.goto(pathToFileURL(target).href);
   assert.deepEqual(errors,[]);
   assert.equal(await p.locator("#stage").isVisible(),demo);
   for(let width of [1360,800,641,576,390,320]){
    await p.setViewportSize({width,height:1120});
    for(let s of [15,16,17]){
     await p.locator('[data-step="'+s+'"]').click();
     const size=await p.evaluate(()=>[document.body.scrollWidth,innerWidth]);
     assert(size[0]<=size[1]+1,"Overflow "+width+" "+s+" "+size);
     if(capture&&folder&&(width===1360||width===390)){
      await p.evaluate(()=>scrollTo(0,0));
      let f=path.join(folder,(demo?"lab":"stats")+s+"-"+width+".png");
      if(width===1360)await p.screenshot({path:f});
      else if(demo)await p.locator("#stage").screenshot({path:f});
     }
     if(demo){
      const count=await p.locator("#which option").count();
      if(width===1360){
       for(let j=0;j<count;j++){
        await p.selectOption("#which",{index:j});
        let n=await p.locator("#method option").count();
        for(let k=0;k<n;k++){
         await p.selectOption("#method",{index:k});
         await p.evaluate(()=>{seek(0);seek(+$("slider").max);$("opt").click()});
         assert(!/NaN|undefined|Infinity/.test(await p.locator("#numbers").innerText()));
         assert.equal(await p.locator("#numbers b").count(),4);
        }
       }
       await p.locator('[data-step="'+s+'"]').click();
       await p.evaluate(()=>seek(0));
       await p.click("#play");
       await p.waitForFunction(()=>+document.querySelector("#slider").value>0);
       await p.click("#play");
       await p.click("#next");
       await p.click("#back");
       if(s!==17){
        let cv=p.locator("#view");await cv.scrollIntoViewIfNeeded();
        const b=await cv.boundingBox(),pos=await cv.evaluate(c=>c.toDataURL());
        await p.mouse.move(b.x+110,b.y+80);await p.mouse.down();await p.mouse.move(b.x+165,b.y+120,{steps:4});await p.mouse.up();
        assert.notEqual(pos,await cv.evaluate(c=>c.toDataURL()),"Rotation failed");
       }
      }
     }
     for(let mode of ["R","FT"]){
      for(let group of ["main","miss","stress"]){
       const readout=await p.evaluate(([mode,group])=>{
        document.querySelector('[data-phase="'+mode+'"]').click();document.querySelector('[data-pop="'+group+'"]').click();
        return [document.querySelectorAll("tbody tr").length,document.querySelectorAll("#checks article.fail").length,
                document.querySelector("#report").textContent];
       },[mode,group]);
       assert.equal(readout[0],(mode==="FT"?[10,12,20]:[16,4,8])[s-15]);
       assert.equal(readout[1],mode==="FT"&&s===17?1:0);
       assert(!/undefined|NaN|Infinity/.test(readout[2]));
      }
     }
    }
    assert.deepEqual(errors,[]);
   }
   if(demo){
    let v=await p.evaluate(()=>[D.cases.flex.runs.trust.gate,D.cases.quiet.runs.trust.gate,
       D.cases.flex.runs.trust.pos[40],D.sheet.X.recheck.drag[63],D.sheet.XB.recheck.drag[63],
       D.materials.A.real.length,D.materials.B.prob.length]);
    assert(v[0]>.99&&v[1]<.1&&Math.abs(v[2]-.021371)<.000002);
    assert(Math.abs(v[3]-62.13592)<.0001&&Math.abs(v[4]-50.53362)<.0001);
    assert.deepEqual(v.slice(5),[36,227]);
   }
   console.log("PASS",path.basename(target),"6 sizes, 3 directions, both cohorts and all groups",demo?"with dynamic playback":"");
   await p.close();
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
