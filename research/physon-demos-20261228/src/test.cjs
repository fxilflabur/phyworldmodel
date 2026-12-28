const {chromium}=require(process.env.PLAYWRIGHT_CORE||'playwright-core');
const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict'),{pathToFileURL}=require('node:url');
const out=path.resolve(__dirname,'..'),v=path.join(out,'validation');
(async()=>{
 const b=await chromium.launch({channel:'chrome',headless:true,args:['--disable-dev-shm-usage','--no-first-run']});
 try {
 const c=await b.newContext({viewport:{width:1440,height:982},offline:true}),p=await c.newPage();
 p.setDefaultTimeout(8000);
 const errors=[],net=[],tested=[];
 p.on('pageerror',e=>{errors.push(e.message);console.log(e.message)});
 p.on('request',r=>{if(/^https?:/.test(r.url()))net.push(r.url())});
 await p.goto(pathToFileURL(path.join(out,'Physon-Lab.html')).href);
 const snap=async name=>{await p.waitForTimeout(200);await p.screenshot({path:path.join(v,name+'.png'),fullPage:true})};
 const tab=async n=>{await p.locator('[data-tab="'+n+'"]').click()};
 const press=async (k,z)=>{await p.locator('[data-key="'+k+'"][data-value="'+z+'"]').click()};
 const size=async (w,h)=>p.setViewportSize({width:w,height:h});
 await snap('start');
 await p.locator('#play').click();await p.waitForTimeout(360);assert.ok(await p.evaluate(()=>s.i>31));await p.locator('#play').click();
 for(const t of ['long','normal']){
  await press('size',t);
  for(const a of ['strike','side','cycle','twist','notch']){
   await press('act',a);
   for(const r of ['d','g','t']){
    await press('strategy',r);
    const counts=await p.evaluate(()=>{jump(40);return {n:pack.n,num:tr.f.filter((v,i)=>v>0&&v<=160&&pack.b[i]<pack.bound).length,html:$('facts').textContent}});
    assert(counts.html.includes(counts.num+' 条'));tested.push([t,a,r,counts.num])
   }
  }
 }
 await tab(1);await snap('sensor');await p.evaluate(()=>jump(40));
 for(const z of ['kick','still']){await press('shock',z);for(const r of ['off','fixed','always','online']){await press('sense',r);tested.push([z,r,await p.evaluate(()=>tr.all[40])])}}
 await press('shock','kick');assert((await p.innerText('#facts')).includes('0.03521'));
 assert.equal(await p.evaluate(()=>document.getElementById('sensorImage').naturalWidth),576);
 await tab(2);await snap('sheet');for(const m of ['XB_HR','OPEN','X_HR']){await press('plate',m);tested.push([m,await p.innerText('#facts')])}
 assert((await p.innerText('#facts')).includes('0.01122'));await tab(3);await snap('plan');
 await press('price','0');await press('mode','3');await press('sample','both');await press('piece','1');await press('agent','direct');await p.locator('[data-pick="17"]').click();assert((await p.innerText('#choice h2')).includes('剪切 + 追加施力'));
 await tab(4);await p.waitForFunction(()=>films().length===3&&films().every(v=>v.readyState>=2));await snap('cup');
 await p.locator('#filmPlay').click();await p.waitForTimeout(780);
 const t1=await p.evaluate(()=>films().map(f=>[f.currentTime/f.duration,f.videoWidth]));console.log('Videos',t1);assert(t1.every(v=>v[0]>.29&&v[1]));assert(Math.max(...t1.map(v=>v[0]))-Math.min(...t1.map(v=>v[0]))<.075);
 await press('movie','model');await p.waitForFunction(()=>films().length===1&&films()[0].readyState>=2);await snap('model');
 for(let i=0;i<5;i++){
  await tab(i);
  for(const w of [320,390,786,1110]){
   await size(w,870);
   const over=await p.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1);assert.equal(over,false,'overflow on '+i+' at '+w);
   if(w===390)await snap('mobile'+i)
  }
 }
 await p.locator('#notes').click();assert(await p.isVisible('#about'));await p.locator('#closeNotes').click();
 const stats={configs:tested,playback:t1,errors,net};
 fs.writeFileSync(path.join(v,'test.json'),JSON.stringify(stats,null,2));assert.equal(errors.length,0);assert.equal(net.length,0);
 console.log(tested.length,'recorded physical combinations, planning clicks, 4 films, 4 mobile widths OK')
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
