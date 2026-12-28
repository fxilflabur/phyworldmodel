const {chromium}=require(process.env.PLAYWRIGHT_CORE||'playwright-core'),{pathToFileURL}=require('node:url'),assert=require('node:assert/strict'),path=require('node:path'),dir=path.resolve(__dirname,'../validation');
(async()=>{const b=await chromium.launch({channel:'chrome',headless:true});
 try{
  let c=await b.newContext({viewport:{width:740,height:680},offline:true}),p=await c.newPage();
  p.setDefaultTimeout(5000);p.on('pageerror',e=>console.error(e.message));await p.goto(pathToFileURL(path.join(dir,'inline-preview.html')).href);
  const f=p.frameLocator('iframe');await f.locator('canvas').waitFor();
  for(const [tag,events]of Object.entries({shear:[0,1,1,1],oblique:[0,0,11,54],bend:[0,12,15,15]})){
   await f.locator('[data-mode="'+tag+'"]').click();
   for(let i=0;i<=3;i++){await f.locator('input').fill(String(i));const label=await f.locator('[data-readout]').innerText();assert(label.includes(' '+events[i]+' '),label)}
  }
  await f.locator('[data-mode="oblique"]').click();await p.screenshot({path:path.join(dir,'inline.png')});await p.setViewportSize({width:320,height:600});await p.waitForTimeout(180);await p.screenshot({path:path.join(dir,'inline320.png')});
  await f.locator('[data-start]').click();assert((await f.locator('[data-readout]').innerText()).includes(' 0 '));console.log('Validated 12 frame and action combinations and reset.')
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
