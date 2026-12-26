// Optional offline browser check. Requires playwright-core and a locally installed Chromium.
const { chromium } = require('playwright-core');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const assert = require('node:assert/strict');
(async () => {
  const browser = await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN});
  try {
    let visited=0;
    for (const width of [1280, 768, 360, 320]) {
      const page=await browser.newPage({viewport:{width,height:900},colorScheme:width===768?'dark':'light',offline:true});
      const errors=[];
      page.on('pageerror',e=>errors.push(e.message));
      await page.goto(pathToFileURL(path.resolve(__dirname,'../../../docs/P2-review.html')).href);
      await page.waitForSelector('#budgetPick button',{timeout:3000});
      if (process.env.P2_PREVIEW) {
        await page.screenshot({path:path.join(process.env.P2_PREVIEW,'panel-'+width+'.png'),fullPage:true});
      }
      const test=await page.evaluate(() => {
        const report=JSON.parse(document.querySelector('#study').textContent);
        let total=0;
        for (const key of ['nominal','stress','main']) {
          const sel=document.querySelector('#group');
          sel.value=key;
          sel.dispatchEvent(new Event('change'));
          const rows=report[key].values[key==='main'?'learned':'tiny_matched'];
          for (const b of document.querySelectorAll('#budgetPick button')) {
            b.click();
            const selected=b.dataset.v;
            const expected=rows[selected][0].toFixed(4);
            if (!document.querySelector('#bDetail').textContent.includes(expected)) throw Error('budget mismatch');
            if (document.querySelector('#bTable tr td:nth-child(2)').textContent!==expected) throw Error('table mismatch');
            if (key==='stress' && document.querySelector('#bDetail').textContent.includes('×')) throw Error('invented stress latency');
            for (const h of document.querySelectorAll('#stepPick button')) {
              h.click();
              const v=report[key].motion.AP[h.dataset.v].toFixed(7);
              if (!document.querySelector('#aDetail').textContent.includes(v)) throw Error('step mismatch');
              if (document.documentElement.scrollWidth>window.innerWidth+1) throw Error('horizontal overflow at '+window.innerWidth);
              total++;
            }
          }
        }
        for (const c of document.querySelectorAll('canvas')) {
          const pixels=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
          if (pixels.filter((v,i)=>i%4===3&&v>0).length<500) throw Error('blank figure');
        }
        return total;
      });
      assert.equal(test,68);
      assert.deepEqual(errors,[]);
      visited+=test;
      await page.close();
    }
    console.log('PASS',visited,'group/budget/horizon viewport checks');
  } finally {
    await browser.close();
  }
})().catch(err=>{console.error(err);process.exitCode=1});
