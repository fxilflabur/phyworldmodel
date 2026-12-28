const{chromium}=require(process.env.PLAYWRIGHT_CORE||'playwright-core'),path=require('node:path'),fs=require('node:fs'),url=require('node:url'),assert=require('node:assert/strict');
(async()=>{
 const dir=path.resolve(process.argv[2]||'checks');fs.mkdirSync(dir,{recursive:true});
 const b=await chromium.launch({channel:'chrome',headless:true});
 try{
 const c=await b.newContext({offline:true,viewport:{width:1440,height:1040},acceptDownloads:true});
 const p=await c.newPage(),errors=[],urls=[],report={};p.setDefaultTimeout(8000);
 p.on('pageerror',e=>{console.log(e.message);errors.push(e.message)});p.on('request',r=>{if(/^https?:/.test(r.url()))urls.push(r.url())});
 await p.goto(url.pathToFileURL(path.join(__dirname,'Cup-Lab.html')).href);
 const pic=async name=>{await p.evaluate(()=>Promise.all([...document.querySelectorAll('#grid img')].map(f=>f.decode())));await p.screenshot({path:path.join(dir,name+'.png'),fullPage:true})};
 const t=async n=>p.click('[data-t="'+n+'"]'),opt=k=>p.click('[data-opt="'+k+'"]');
 async function count(key,j,arr){
  await p.locator('#seek').fill(String(j));const ids=await p.evaluate(()=>[...document.querySelectorAll('figure b')].map(x=>+x.innerText));
  if(arr)assert.deepEqual(ids,arr);report[key]=ids;await pic(key)
 }
 await pic('open');await count('saved',32,[98,98,98]);await count('double',87,[380,320,282]);await opt('side');await count('stop',87,[380,320,99]);
 await t(0);await count('single',55,[350,155,92]);await opt('side');await count('flank',55,[350,155,137]);
 await t(2);await count('wipe',87,[320,334]);await opt('handle');await count('wipeH',87,[282,263]);await opt('rim');await count('wipeR',87,[380,362]);
 await t(3);await count('resume',87,[247,247,280]);await opt('rim');await count('resumeR',87,[187,187,167]);await opt('handle');await count('resumeH',87,[255,255,293]);
 await opt('bl');await count('nativeH',87,[282,282,511]);await opt('rim');await count('nativeR',87,[380,380,806]);await opt('wall');await count('nativeW',87,[320,320,694]);await count('nativeBefore',24);
 await t(4);await count('speed',55,[26,155,320]);await t(5);await count('baseline',55,[1455,184,0]);
 await t(1);await p.click('#wire');const bb=await p.locator('canvas').first().boundingBox();const prev=await p.evaluate(()=>az);await p.mouse.move(bb.x+50,bb.y+50);await p.mouse.down();await p.mouse.move(bb.x+160,bb.y+90);await p.mouse.up();assert.notEqual(prev,await p.evaluate(()=>az));
 await p.screenshot({path:path.join(dir,'wire.png'),fullPage:true});await p.click('#photo');await p.click('#play');await p.waitForTimeout(490);assert(+(await p.inputValue('#seek'))>44);await p.click('#play');
 const down=p.waitForEvent('download');await p.click('#download');const dl=await down;assert(fs.readFileSync(await dl.path()).equals(fs.readFileSync(path.join(__dirname,'results/Cup-S1.zip'))));
 await p.click('#about');await p.click('#close');
 for(let w of [320,390,768,1100]){await p.setViewportSize({width:w,height:850});for(let k=0;k<6;k++){
  await t(k);assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'width '+w+' tab '+k);if(w==390&&k===1)await pic('mobile')
 }}
 const frames=await p.evaluate(async()=>{
  let n=0;
  for(let [name,set]of Object.entries(D.images)){
   await Promise.all(set.filter(Boolean).map(async data=>{const photo=new Image();photo.src='data:image/webp;base64,'+data;await photo.decode();if(photo.naturalWidth!==506)throw Error(name);n++}))
  }return n
 });assert.equal(frames,1619);assert.equal(errors.length,0);assert.equal(urls.length,0);
 fs.writeFileSync(path.join(dir,'web.json'),JSON.stringify({report,frames,download:true,rotation:true,widths:[320,390,768,1100],errors,urls},null,2));console.log('UI PASS',frames,'frames',Object.keys(report).length,'measurements')
 } finally {await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
