// Disconnected checks for the small public-in-repo comparison and optional private demonstration.
const {chromium}=require("playwright-core");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const assert=require("node:assert/strict");
(async()=>{
 const folder=process.argv[2],preview=!!process.env.FT_PREVIEW;
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN});
 try{
  for(const demo of folder?[true,false]:[false]){
   const file=demo?path.resolve(folder,"FT8-10-lab.html"):path.resolve(__dirname,"../../../docs/FT8-10-review.html");
   const page=await browser.newPage({viewport:{width:1280,height:1010},offline:true});
   let errors=[];
   page.on("pageerror",e=>errors.push(e.message));
   page.on("request",r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
   await page.goto(pathToFileURL(file).href);
   assert.deepEqual(errors,[]);
   for(const width of [1280,768,620,390,320]){
    await page.setViewportSize({width,height:1010});
    for(const stage of [10,9,8]){
     await page.locator('[data-tab="'+stage+'"]').click();
     if(demo&&stage===9)await page.locator("#rgb").evaluate(im=>im.decode());
     if(folder&&preview&&[1280,390].includes(width)){
      await page.screenshot({path:path.join(folder,(demo?"replay-":"report-")+stage+"-"+width+".png"),fullPage:true});
     }
     const result=await page.evaluate(({demo,stage,width})=>{
      const id=k=>document.getElementById(k),check=(val,msg)=>{if(!val)throw Error(msg)};
      const fire=(key,v,evt="change")=>{id(key).value=v;id(key).dispatchEvent(new Event(evt))};
      const items=key=>[...id(key).options].map(o=>o.value);
      const view=()=>{
       check(document.documentElement.scrollWidth<=innerWidth+1,"page overflow "+innerWidth);
       for(const el of document.querySelectorAll("button,select,table,canvas,output")){
        if(!el.offsetWidth)continue;
        check(el.scrollWidth<=el.clientWidth+2,"overflow "+el.outerHTML.slice(0,95));
       }
       check(!/NaN|undefined|Infinity/.test(document.body.innerText),"invalid number or key");
      };
      check(demo!==id("demo").hidden,"demo detection");
      view();
      let scenarios=0,tests=0;
      const d=JSON.parse(id("dataset").textContent);
      for(const panel of items("trial"))for(const group of items("group"))for(const feed of stage===8?items("feed"):["X"]){
       fire("trial",panel);fire("group",group);fire("feed",feed);
       check(id("history").hidden===(panel==="10F"),"fine reference should not synthesize history");
       if(panel!=="10F"){
        for(const k of items("candidate")){
         fire("candidate",k);fire("scrub",id("scrub").max,"input");
         const ref=d.rows[panel][group][k];
         check(id("readCandidate").textContent.endsWith(ref.pos.toFixed(6)),"formal endpoint");
         if(stage!==10){
          fire("scrub",panel.endsWith("R")?0:15,"input");
          check(id("readCandidate").textContent.endsWith(ref.post48.toFixed(6)),"sensor stop");
         }
        }
       }
       for(const metric of (width===1280||width===320?items("metric"):["pos"])){
        fire("metric",metric);
        const ref=d.rows[panel][group];
        const len=Object.keys(ref).filter(k=>stage!==8||k.startsWith(feed+"_")).length;
        const rows=[...id("rows").rows];
        check(rows.length===len,"rows");
        for(const tr of rows){
         const value=tr.cells[1].innerText;
         const mark=ref[tr.dataset.path][metric];
         if(mark===null){check(value==="—","missing value");continue}
         const x=value.endsWith("%")?mark*100:mark;
         check(Math.abs(x-parseFloat(value))<=.5001*Math.pow(10,-(value.split(".")[1]?.replace("%","").length||0)),"rounding "+value+" "+x);
        }
        check(id("matrix").hidden===(group!=="main"||panel==="10F"),"gate visibility");
        scenarios++;view();
       }
      }
      if(demo){
       const at=stage===10?0:32,last=stage===10?40:64;
       for(const k of items("method")){
        fire("method",k);
        const row=d.demo.paths[k];
        const stamp=new Int16Array(Uint8Array.from(atob(row.first),c=>c.charCodeAt(0)).buffer);
        const instants=stage===10?[0,8,9,21,32,40]:[32,36,44,48,49,60,64];
        for(const step of instants){
         fire("time",step,"input");tests++;
         const actual=[...id("stats").querySelectorAll("strong")].map(el=>Number(el.innerText));
         check(actual[3]===Number(row.error[step-at].toFixed(6)),"trajectory readout");
         const count=stamp.reduce((n,s)=>n+(s>4*at&&s<=step*4?1:0),0);
         check(actual[stage===10?2:0]===count,"event count");
         if(stage===9){
          const received=Math.min(4,Math.floor((step-at)/4));
          const seen=id("seenRows").rows;
          if(row.seen&&received){
           check(seen.length===received&&Number(seen[received-1].cells[1].innerText)===row.seen[received-1].length,"sensor count");
          }else check(seen[0].cells.length===1,"unexpected packet");
          check(id("rgbCap").innerText.includes(32+4*received),"future pixels");
         }
        }
        view();
       }
       for(const key of items("curve")){fire("curve",key);view()}
       for(const key of ["wire","compare"]){id(key).click();id(key).click()}
       id("jump").click();
       check(+id("time").value===(stage===10?9:48),"event time");
       id("next").click();id("prev").click();view();
       const c=id("scene"),pixels=c.getContext("2d").getImageData(0,0,c.width,c.height).data;
       check(pixels.filter((x,i)=>i%4===1&&x>110).length>300,"blank canvas");
       if(stage===10){fire("zoom",160,"input");id("reset").click();check(+id("zoom").value===100,"camera")}
      }
      return [scenarios,tests];
     },{demo,stage,width});
     console.log("PASS",width,stage,demo?"lab":"report",...result);
     assert.deepEqual(errors,[]);
    }
   }
   if(demo){
    await page.locator('[data-tab="10"]').click();
    await page.locator("#play").click();
    await page.waitForFunction(()=>+document.getElementById("time").value>23,null,{timeout:5000});
    await page.locator("#play").click();
    assert.equal(await page.locator("#play").textContent(),"播放");
    await page.locator("#scene").evaluate(cv=>cv.scrollIntoView({block:"center"}));
    const box=await page.locator("#scene").boundingBox();
    assert.equal(await page.evaluate(({x,y})=>document.elementFromPoint(x+80,y+85).id,box),"scene");
    const before=await page.locator("#scene").evaluate(cv=>cv.toDataURL());
    await page.mouse.move(box.x+80,box.y+85);
    await page.mouse.down();await page.mouse.move(box.x+170,box.y+145,{steps:5});await page.mouse.up();
    const after=await page.locator("#scene").evaluate(cv=>cv.toDataURL());
    assert.ok(before!==after,"drag must rotate the mesh");
   }
   assert.deepEqual(errors,[]);
   await page.close();
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
