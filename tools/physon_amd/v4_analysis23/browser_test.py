"""Offline navigation, playback, mobile fit, figure integrity and screenshot checks."""
from pathlib import Path
import sys,json,os
from playwright.sync_api import sync_playwright


def chromium(p):
    opts=dict(headless=True,args=["--disable-network","--disable-background-networking","--no-first-run"])
    if not Path(p.chromium.executable_path).is_file():
        if os.name=="nt":
            opts["executable_path"]=r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    return p.chromium.launch(**opts)


def run(path,out,full):
    out.mkdir(exist_ok=True,parents=True)
    captures=[]
    fails=[]
    with sync_playwright() as p:
        browser=chromium(p)
        ctx=browser.new_context(viewport=dict(width=1440,height=1000),offline=True,locale="zh-CN")
        page=ctx.new_page()
        page.on("pageerror",lambda e:fails.append(str(e)))
        page.on("request",lambda r:fails.append(r.url[:120]) if r.url.startswith(("http:","https:")) else None)
        page.goto(path.as_uri(),wait_until="load")
        if fails:
            raise ValueError(fails)
        page.wait_for_function("() => window.lab && document.querySelectorAll('.pane').length===2",timeout=15000)
        page.evaluate("() => document.fonts.ready")
        widths=[1440,1100,840,768,560,390,320] if full else [1440,390]
        for w in widths:
            page.set_viewport_size(dict(width=w,height=1000))
            tabs=("glass","material","world","events","breaks") if page.locator("#matTab").is_visible() else ("glass","world","events","breaks")
            for t in tabs:
                page.locator("button[data-task="+t+"]").click()
                page.evaluate("() => window.scrollTo(0,0)")
                assert page.evaluate("() => lab.status().task")==t
                page.locator("#home").click()
                size=page.evaluate("() => [document.body.scrollWidth,document.documentElement.clientWidth]")
                if size[0]>size[1]+1:
                    fails.append([w,t,"overflow",size])
                if w in (1440,390) and (w==1440 or t=="glass" or full):
                    page.screenshot(path=str(out/f"{t}_{w}.png"),full_page=full or w==390,animations="disabled")
                count=page.locator(".pane").count()
                assert count==(2 if t=="glass" else 3)
                for i in range(count):
                    data=page.locator(".pane canvas").nth(i).evaluate("""c=>{
                      const b=c.getBoundingClientRect();
                      const pixels=c.getContext("2d").getImageData(0,0,c.width,c.height).data;
                      let n=0;for(let j=3;j<pixels.length;j+=4)if(pixels[j]>128)n++;
                      return [b.width,b.height,n,c.getAttribute("aria-label")]
                    }""")
                    if data[2]<400 or data[0]<110 or not data[3]:
                        fails.append([w,t,"drawing",data])
                page.locator("#keys button").last.click()
                assert page.evaluate("()=>lab.status().frame")==(600 if t in ("glass","material") else 160)
                counts=[page.locator(".pane .current").nth(j).inner_text().splitlines()[0] for j in range(count)]
                if t=="glass":
                    assert counts==["296","109"],counts
                captures.append([w,t,counts])
                if w==1440:
                    page.locator("#prev").click()
                    assert page.evaluate("()=>lab.status().frame")==(599 if t in ("glass","material") else 156)
                    page.locator("#next").click()
                    if t=="material":
                        assert counts==["109","336","347"],counts
                        page.locator("#spec").select_option("1")
                        assert page.locator(".current").nth(2).inner_text().startswith("284")
                    if t not in ("glass","material"):
                        page.locator("#error").click()
                        assert page.locator("#bandLegend").is_visible()
                        page.locator("#error").click()
                        assert page.locator("#bandLegend").is_hidden()
                    if t=="glass":
                        page.screenshot(path=str(out/"glass_end.png"),animations="disabled")
                    if t=="world":
                        page.locator("#spec").select_option("2")
                        page.locator("#error").click()
                        page.screenshot(path=str(out/"world_error.png"),animations="disabled")
                        page.locator("#error").click()
                    for control in ("cut","bond"):
                        button=page.locator("#"+control)
                        prev=button.get_attribute("aria-pressed")
                        button.click()
                        assert button.get_attribute("aria-pressed")!=prev
                        button.click()
                    page.locator("#keys button").first.click()
                    page.locator("#play").click()
                    page.wait_for_function("() => lab.status().frame>0",timeout=3500)
                    page.locator("#play").click()
                    assert not page.evaluate("() => lab.status().playing")
                    for item in (("spec",) if t=="material" else ("spec","pair")):
                        for j in range(page.locator("#"+item+" option").count()):
                            page.locator("#"+item).select_option(str(j))
                            page.locator("#keys button").last.click()
                            assert page.evaluate("()=>lab.status().frame")==(600 if t in ("glass","material") else 160)
                    if t=="glass":
                        for j in range(6):
                            page.locator("#unload").select_option(index=j)
                            assert page.locator("#energyValue").inner_text()
                    if t=="events":
                        assert page.locator("#picts .sensor").count()==3
                        assert page.locator("#picts img").count()==2
        if full:
            assert page.locator("#summary table tbody tr").count()==4
            assert page.locator("#details table tbody tr").count()==13 and len(tabs)==5
        checks=dict(url=path.name,widths=widths,failures=fails,views=captures,offline=True,full=full)
        (out/"checks.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding="utf8")
        browser.close()
        if fails:
            raise RuntimeError(fails)
        print("PASS",len(captures),"layouts; offline; counts and gestures",flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]),"--full" in sys.argv[3:])
