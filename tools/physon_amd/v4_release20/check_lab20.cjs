// Browser-only checks. Neither artifact is allowed to request external media.
const {chromium}=require("playwright-core");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const assert=require("node:assert/strict");
(async()=>{
 const root=process.argv[2],capture=!!process.env.FT_PREVIEW;
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN});
 try{
  for(let demo of root?[true,false]:[false]){
   const file=demo?path.resolve(root,"FT18-20-lab.html"):path.resolve(__dirname,"../../../docs/FT18-20-review.html");
   const p=await browser.newPage({viewport:{width:1360,height:1160},offline:true});
   const errors=[];
   p.setDefaultTimeout(7000);
   p.on("pageerror",e=>errors.push(e.message));
   p.on("request",r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
   await p.goto(pathToFileURL(file).href);
   assert.deepEqual(errors,[]);
   for(let width of [1360,850,641,578,390,320]){
    await p.setViewportSize({width,height:1160});
    for(let k of ["A","B","P","V"]){
     await p.locator('[data-part="'+k+'"]').click();
     let layout=await p.evaluate(()=>[document.body.scrollWidth,innerWidth]);
     assert(layout[0]<=layout[1]+1,"Overflow "+k+" at "+width+" "+layout);
     const watch=demo&&k!=="P";
     assert.equal(await p.locator("#stage").isVisible(),watch);
     assert.equal(await p.locator("#plane").isVisible(),k==="P");
     if(capture&&root&&(width===1360||width===390)){
      await p.evaluate(()=>scrollTo(0,0));
      let dst=path.join(root,(demo?"lab20-":"statistics20-")+k+"-"+width+".png");
      if(width===1360)await p.screenshot({path:dst});
      else if(demo)await p.locator(watch?"#stage":"#plane").screenshot({path:dst});
     }
     let snapshots=await p.evaluate(()=>{
      const rows=[];
      for(let option of $("group").options){
       $("group").value=option.value;$("group").dispatchEvent(new Event("change"));
       rows.push([document.querySelectorAll("#data tbody tr").length,$("report").innerText]);
      }
      return rows;
     });
     assert.equal(snapshots.length,({A:7,B:6,P:3,V:6})[k]);
     for(const [n,label] of snapshots){
      assert.equal(n,({A:16,B:4,P:10,V:8})[k]);
      assert(!/undefined|NaN|Infinity/.test(label));
     }
     if(k==="P"){
      const ledger=p.locator("#ledger");
      for(let mode of ["prev","new"])for(let sensor of ["X","XB"])for(let group of ["main","stress"]){
       const [ok,n]=await p.evaluate(([mode,sensor,group])=>{
        $("policy").value=mode;$("sensor").value=sensor;$("population").value=group;chart();
        return [hit.filter(p=>p.z[3]).length===S.P[group][sensor+"_"+mode].joint_n,hit.length]
       },[mode,sensor,group]);
       assert(ok);assert.equal(n,group==="main"?512:256)
      }
      await ledger.click({position:{x:105,y:140}});
      assert((await p.locator("#plateHint").innerText()).includes("错误力"))
     }
     if(watch&&width===1360){
      const v=await p.evaluate(()=>{
       const records=[];
       for(let j of $("case").options)for(let m of $("method").options){
        $("case").value=j.value;$("method").value=m.value;
        for(let i of [0,17,+$("slider").max]){
         $("opt").checked=!$("opt").checked;seek(i);
         records.push($("numbers").textContent+" "+$("snapshot").textContent);
        }
       }
       return records
      });
      assert(!v.some(t=>/undefined|NaN|Infinity/.test(t)));
      await p.locator('[data-part="'+k+'"]').click();
      if(k==="A"){
       let photos=await p.evaluate(()=>{seek(14);let cv=document.querySelector("#gallery canvas");const a=cv.toDataURL();$("channel").click();return [a!==cv.toDataURL(),D.motion.kick.runs.online.gate[4][0],D.motion.still.runs.online.gate[4][0]]});
       assert.deepEqual(photos,[true,1,0])
      }
      if(k==="B"){
       const stamp=await p.locator("#snapshot").innerText();
       assert(stamp.includes("231")&&stamp.includes("54 个内部物元")&&stamp.includes("365 条内部候选键"),stamp)
      }
      await p.evaluate(()=>seek(0));await p.click("#play");
      await p.waitForFunction(()=>+document.querySelector("#slider").value>0);
      await p.click("#play");await p.click("#back");await p.click("#next");
      const cv=p.locator("#view");await cv.scrollIntoViewIfNeeded();
      const b=await cv.boundingBox(),start=await cv.evaluate(c=>c.toDataURL());
      await p.mouse.move(b.x+80,b.y+60);await p.mouse.down();await p.mouse.move(b.x+172,b.y+164,{steps:4});await p.mouse.up();
      assert(start!==await cv.evaluate(c=>c.toDataURL()),"interaction did not redraw the world")
     }
     if(k!=="V"){
      await p.locator('[data-round="1"]').click();
      const read=await p.evaluate(()=>{
       const signals=[];
       for(const y of $("group").options){
        $("group").value=y.value;stats();
        signals.push([all("#data tbody tr").length,$("report").textContent])
       }
       return signals
      });
      assert.equal(read.length,({A:4,B:5,P:3})[k]);
      for(let [n,s] of read){
       assert.equal(n,({A:6,B:5,P:10})[k]);
       assert(!/NaN|undefined|Infinity/.test(s))
      }
      if(k==="P"){
       const compared=await p.evaluate(()=>{ $("population").value="main";$("policy").value="protected";$("sensor").value="XB";chart();
         return [hit.length,hit.filter(a=>a.z[3]).length,S.P.main.XB_protected.joint_n]});
       assert.equal(compared[0],1024);assert.equal(compared[1],compared[2])
      }else if(demo){
       await p.evaluate(()=>{seek(40);$("opt").click()});
       assert(!/NaN|undefined|Infinity/.test(await p.locator("#numbers").innerText()));
       if(k==="A")assert((await p.locator("#snapshot").innerText()).includes("89"));
       if(k==="B")assert((await p.locator("#snapshot").innerText()).includes("231"));
      }
      if(capture&&root&&width===1360){
       await p.evaluate(()=>scrollTo(0,0));
       await p.screenshot({path:path.join(root,(demo?"confirm20-":"recheck20-")+k+".png")});
      }
      await p.locator('[data-round="0"]').click()
     }
     assert(!/undefined|NaN|Infinity/.test(await p.locator("body").innerText()));
     assert.deepEqual(errors,[])
    }
   }
   console.log("PASS",path.basename(file),"6 viewport widths, 4 sections, 34 groups across both panels, per-case scatter",demo?"and 3D replay":"");
   await p.close();
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
