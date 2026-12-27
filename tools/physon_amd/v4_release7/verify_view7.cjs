// Disconnected browser checks on both the Git summary and independently generated synthetic replay.
const {chromium}=require("playwright-core");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const assert=require("node:assert/strict");
(async()=>{
 const folder=process.argv[2],preview=!!process.env.FT_PREVIEW;
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN});
 try{
  for(const size of [1280,768,620,390,320]){
   for(const demo of folder?[false,true]:[false]){
    let file=demo?path.resolve(folder,"FT7-observer-lab.html"):path.resolve(__dirname,"../../../docs/FT7-review.html");
    const page=await browser.newPage({viewport:{width:size,height:980},offline:true});
    let errors=[];page.on("pageerror",e=>errors.push(e.message));
    await page.goto(pathToFileURL(file).href);
    assert.deepEqual(errors,[]);
    if(folder&&preview)await page.screenshot({path:path.join(folder,(demo?"lab-":"table-")+size+".png"),fullPage:true});
    const result=await page.evaluate(demo=>{
     const id=k=>document.getElementById(k);
     const click=k=>document.querySelector("[data-tab="+k+"]").click();
     const change=(key,v,evt="change")=>{id(key).value=v;id(key).dispatchEvent(new Event(evt))};
     const opt=k=>[...id(k).options].map(o=>o.value);
     const require=(x,s)=>{if(!x)throw Error(s)};
     const verify=()=>{
      require(document.documentElement.scrollWidth<=innerWidth+1,"page overflow "+innerWidth);
      for(let elem of document.querySelectorAll("button,select,table,canvas,output")){
       if(!elem.offsetWidth)continue;
       require(elem.scrollWidth<=elem.clientWidth+2,"overflow "+elem.outerHTML.slice(0,100));
      }
      require(!/NaN|undefined|Infinity/.test(document.body.innerText),"number");
     };
     let counts=[0,0,0];
     const d=JSON.parse(id("data").textContent);
     require(document.querySelector("[data-tab=demo]").hidden!==demo,"wrong demo availability");
     if(!demo){
      click("confirm");
      for(const g of opt("group"))for(const c of opt("cond"))for(const b of opt("other")){
       change("group",g);change("cond",c);change("other",b);
       const x=d.pairs[[g,c,b].join("/")];
       require(+id("delta").textContent.replace("%","").replace("−","-")===+(100*x.relative).toFixed(2),"wrong change");
       for(const t of [32,36,48,56,64]){
        change("horizon",t,"input");
        require(id("atvalue").textContent.includes(d.curves[g+"/"+c+"_HR"][t-32].toFixed(6)),"wrong curve");
        counts[0]++;
       }
       verify();
      }
      click("belief");
      for(const c of opt("matCond"))for(const t of opt("matTime")){
       change("matCond",c);change("matTime",t);
       require(id("matRows").rows[3].cells[1].innerText===d.fixed[c+"_H/"+t].E.toFixed(5),"invalid metric");
       require(id("pulseRows").querySelector(".em").cells[0].innerText===t,"pulse");
       counts[1]++;verify();
      }
     }else{
      click("demo");
      const decode=s=>new Uint8Array([...atob(s)].map(ch=>ch.charCodeAt(0)));
      for(const c of opt("feed")){
       change("feed",c);
       const a=d.demo.paths[c+"_HR"];
       for(const b of opt("againstDemo")){
        change("againstDemo",b);
        const right=d.demo.paths[["OPEN","ref"].includes(b)?b:c+"_"+b];
        for(const t of [32,36,40,44,48,56,64]){
         change("slider",t,"input");
         require(id("errA").textContent.includes(a.error[t-32].toFixed(6)),"A position error");
         require(id("errB").textContent.includes(right.error[t-32].toFixed(6)),"B position error");
         require(id("bondRows").rows.length===Math.max(1,a.times.filter(t0=>t>=t0).length),"causality");
         if(a.times.includes(t)){
          id("before").click();
          require(id("errA").textContent.includes(a.before[a.times.indexOf(t)].toFixed(6)),"prior error");
          id("before").click();
         }
         if(t===64){
          for(const [key,data] of [["countA",a],["countB",right]]){
           if(!data.cause)continue;
           const v=decode(data.cause);
           const expected=[1,2,3].map(code=>v.filter(x=>x===code).length);
           const got=[...id(key).querySelectorAll("b")].map(x=>Number(x.textContent.replaceAll(",","")));
           require(got[0]===expected.reduce((l,r)=>l+r,0)&&expected.every((x,i)=>x===got[i+1]),"event ledger");
          }
         }
         counts[2]++;
        }
        verify();
       }
      }
      for(const paint of opt("paint"))for(const zoom of opt("zoom")){
       change("slider",48,"input");change("paint",paint);change("zoom",zoom);
       const cv=id("leftMesh"),bb=cv.getBoundingClientRect();
       const n=cv.getContext("2d").getImageData(0,0,cv.width,cv.height).data;
       require(n.filter((v,i)=>i%4===3&&v>0).length>2400,"empty grid");
       cv.dispatchEvent(new MouseEvent("click",{clientX:bb.left+.74*bb.width,clientY:bb.top+.41*bb.height}));
       require(+id("bond").value!==7571,"no selection");
       verify();
      }
      change("bond",0);id("sampleCut").click();require(id("pickInfo").innerText.includes("推断补断"),"missing event");
      change("bond",15129);change("slider",48,"input");verify();
      id("prev").click();require(+id("slider").value===47,"prev");
      id("next").click();require(+id("slider").value===48,"next");
     }
     return counts;
    },demo);
    if(demo){
     await page.locator("#run").click();
     await page.waitForFunction(()=>+document.getElementById("slider").value>48,{},{timeout:6000});
     await page.locator("#run").click();
     assert.equal(await page.locator("#run").textContent(),"播放");
    }else if(folder&&preview&&size===1280){
     await page.screenshot({path:path.join(folder,"belief.png"),fullPage:true});
    }
    assert.deepEqual(errors,[]);
    console.log("PASS",size,demo?"replay":"report",result);
    await page.close();
   }
  }
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
