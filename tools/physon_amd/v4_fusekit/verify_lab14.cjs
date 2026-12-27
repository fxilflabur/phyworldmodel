// Execute both artifacts offline. Compare the UI with the compact numerical records at every breakpoint.
const {chromium}=require("playwright-core");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const assert=require("node:assert/strict");
(async()=>{
 const folder=process.argv[2],capture=!!process.env.FT_PREVIEW;
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN});
 try{
  for(const demo of folder?[true,false]:[false]){
   const file=demo?path.resolve(folder,"FT11-14-lab.html"):path.resolve(__dirname,"../../../docs/FT11-14-review.html");
   const page=await browser.newPage({viewport:{width:1330,height:1000},offline:true});
   page.setDefaultTimeout(6500);
   let errors=[];
   page.on("pageerror",e=>errors.push(e.message));
   page.on("request",r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
   await page.goto(pathToFileURL(file).href);
   assert.deepEqual(errors,[]);
   for(const width of [1330,822,660,390,320]){
    await page.setViewportSize({width,height:1000});
    for(const stage of [13,14,11,12]){
     await page.locator('[data-stage="'+stage+'"]').click();
     if(demo&&stage>=13){
      await page.waitForFunction(()=>[...document.querySelectorAll(".shot canvas")].every(c=>
        c.getContext("2d").getImageData(0,0,192,192).data.some((v,i)=>i%4===1&&v>100)));
     }
     if(folder&&capture&&[1330,390].includes(width)){
      await page.screenshot({path:path.join(folder,(demo?"fusion":"formal")+"-"+stage+"-"+width+".png"),fullPage:true});
     }
     const result=await page.evaluate(({demo,stage,width})=>{
      const id=k=>document.getElementById(k),check=(v,s)=>{if(!v)throw Error(s)};
      const change=(k,v,e="change")=>{id(k).value=v;id(k).dispatchEvent(new Event(e))};
      const options=id0=>[...id(id0).options].map(b=>b.value);
      const d=JSON.parse(id("dataset").textContent);
      const checkPage=()=>{
       check(document.documentElement.scrollWidth<=innerWidth+1,"page overflow "+innerWidth);
       for(const el of document.querySelectorAll("button,select,table,canvas,output")){
        if(!el.offsetWidth)continue;
        check(el.scrollWidth<=el.clientWidth+2,"overflow "+el.outerHTML.slice(0,95));
       }
       check(!/NaN|undefined|Infinity/.test(document.body.innerText),"nonfinite field");
      };
      check(demo!==id("demo").hidden,"hidden demo");
      checkPage();
      let n=0,m=0;
      for(const round of ["main","again"]){
       change("round",round);
       for(const g of options("group"))for(const feed of options("feed")){
       change("group",g);change("feed",feed);
       const source=round==="main"?d:d.recheck;
       const keep=k=>stage>=13||(stage===12&&round==="again")||k.startsWith(feed+"_");
       const original=source.summary[stage][g],num=Object.keys(original).filter(keep).length;
       for(const k of (width===1330||width===320?options("metric"):["pos","f1"])){
        change("metric",k);
        const list=[...id("rows").rows];
        check(list.length===num,"missing methods");
        const applies=source.gates.filter(v=>+v.stage===stage&&(v.group||"main")===g&&keep(v.left));
        check(id("decisions").hidden===!applies.length,"gate scope");
        check(id("decisions").children.length===applies.length,"branch count");
        for(const [index,gate] of applies.entries())check(id("decisions").children[index].querySelector("mark").textContent===(gate.passed==="True"?"通过":"未通过"),"incorrect gate");
        for(const tr of list){
         const mark=original[tr.dataset.arm][k],written=tr.cells[1].innerText;
         if(mark===null){check(written==="—","missing metric");continue}
         const val=written.endsWith("%")?mark*100:mark;
         check(Math.abs(val-parseFloat(written))<=Math.max(5.1e-7,Math.abs(val)*.006,.00501*(written.endsWith("%")||val>=10)),"wrong metric "+written+" "+val);
        }
        checkPage();n++;
       }
       for(const arm of options("modelA")){
        change("modelA",arm);
        const base=stage>=13?0:32;
        for(const ix of [0,stage>=13?24:16,stage>=13?40:32]){
         change("at",ix+base,"input");
         check(id("outA").innerText.endsWith(original[arm].curve[ix].toFixed(6)),"wrong official frame");
        }
       }
      }
      }
      if(!demo)return [n,m];
      const decode=s=>new Int16Array(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);
      for(const example of (stage===14?options("caseKey"):["ft13"])){
       if(stage===14)change("caseKey",example);
       for(const key of options("models")){
        change("models",key);
        const a=stage>=13?d.lab.cases[example].paths[key]:d.lab.sheet["ft"+stage+"_"+key];
        for(const t of (stage>=13?[0,2,5,8,11,14,17,20,24,25,40]:[32,36,40,48,49,56,64])){
         change("slider",t,"input");
         const idx=stage>=13?t:t-32;
         const seen=d.lab.dates.filter(x=>x<=4*t).length-1;
         const choice=stage===14?(seen<0?0:a.online[seen]):null;
         const branch=stage===14?a.branches[choice]:a;
         const actual=[...id("stats").querySelectorAll("b")].map(el=>parseFloat(el.innerText));
         check(actual[0]===Number(branch.error[idx].toFixed(6)),"incorrect causal trajectory");
         const events=decode(branch.first).reduce((n,s)=>n+(s>(stage<13?128:0)&&s<=t*4?1:0),0);
         check(actual[1]===events,"wrong cut count "+[events,actual[1],key,t]);
         if(stage===14){
          const prob=seen<0?[.25,.25,.25,.25]:a.posterior[seen];
          const scores=[...document.querySelectorAll(".belief span:last-child")].map(x=>parseFloat(x.innerText));
          check(scores.length===4&&scores.every((x,i)=>x===Number((100*prob[i]).toFixed(1))),"future posterior shown");
         }
         if(stage>=13&&seen>=0&&key!=="open"){
          const last=d.lab.dates[key==="early"?Math.min(2,seen):seen];
          check(id("status").innerText.endsWith(" "+last),"image clock");
         }
         m++;
        }
        checkPage();
       }
      }
      for(const key of ["reference",...(stage===14?["core"]:[])]){
       id(key).click();checkPage();id(key).click();
      }
      if(stage>=13){
       change("zoom",150,"input");id("reset").click();
       check(+id("zoom").value===100,"zoom reset");
       change("channel","depth");
       if(stage===13)change("models","multi");
       const d0=document.querySelector(".shot canvas");
       check(d0.getContext("2d").getImageData(0,0,192,192).data.some((v,i)=>i%4===1&&v>100),"empty depth");
      }
      const cv=id("scene");
      check(cv.getContext("2d").getImageData(0,0,cv.width,cv.height).data.filter((x,i)=>i%4===1&&x>115).length>175,"empty geometry");
      id("cutoff").click();id("prev").click();id("next").click();
      check(+id("slider").value===(stage>=13?24:48),"controls");
      return [n,m];
     },{demo,stage,width});
     console.log("PASS",width,stage,demo?"lab":"report",...result);
     assert.deepEqual(errors,[]);
    }
   }
   if(demo){
    await page.locator('[data-stage="13"]').click();
    await page.locator("#play").click();
    await page.waitForFunction(()=>+document.getElementById("slider").value>22);
    await page.locator("#play").click();
    assert.equal(await page.locator("#play").textContent(),"播放");
    await page.locator("#channel").selectOption("depth");
    await page.locator(".shot").first().click();
    assert.equal(await page.locator("#picture").isVisible(),true);
    await page.locator("#close").click();
    const cv=page.locator("#scene");
    await cv.evaluate(c=>c.scrollIntoView({block:"center"}));
    const box=await cv.boundingBox();
    const before=await cv.evaluate(c=>c.toDataURL());
    await page.mouse.move(box.x+80,box.y+85);
    await page.mouse.down();await page.mouse.move(box.x+170,box.y+145,{steps:5});await page.mouse.up();
    assert.ok(before!==await cv.evaluate(c=>c.toDataURL()),"drag failed");
   }
   assert.deepEqual(errors,[]);
   await page.close();
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
