"""Offline UI health check for the generated HTML. Uses a clean, network-blocked browser."""
from pathlib import Path
import json
import sys
from playwright.sync_api import sync_playwright


def check(root):
    path = root/"FT25-lab.html"
    errors,requests = [],[]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome",headless=True)
        context = browser.new_context(viewport={"width":1500,"height":1000},offline=True)
        page = context.new_page()
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.on("request",lambda req:requests.append(req.resource_type))
        page.goto(path.resolve().as_uri())
        page.wait_for_function("document.querySelector('#stats2').innerText.length>0",timeout=10000)
        assert len(page.locator("canvas").all())==4
        page.screenshot(path=root/"FT25-preview.png",full_page=True)
        base = page.locator("#stats2").inner_text()
        page.locator("#prev").click()
        assert "156" in page.locator("#clock").inner_text()
        page.locator("#next").click()
        assert "160" in page.locator("#clock").inner_text()
        page.locator("#play").click()
        page.wait_for_function("document.querySelector('#clock').innerText.includes('88')",timeout=3000)
        page.locator("#play").click()
        page.locator("#free").click()
        page.locator("#shape").select_option("long")
        page.locator("#sample").select_option("2")
        page.locator("#method1").select_option("A")
        page.locator("#method2").select_option("I")
        page.locator("#vector").click()
        page.locator("#mid").uncheck()
        page.locator("#projectile").uncheck()
        page.locator("#slice").check()
        c = page.locator("#space1").bounding_box()
        page.mouse.move(c["x"]+50,c["y"]+90)
        page.mouse.down()
        page.mouse.move(c["x"]+165,c["y"]+75,steps=6)
        page.mouse.up()
        page.mouse.wheel(0,-10)
        page.locator("#timeline").click(position={"x":500,"y":30})
        alt = page.locator("#stats2").inner_text()
        assert alt!=base
        assert "8 × 5 × 5" in page.locator("#shape option:checked").inner_text()
        page.screenshot(path=root/"FT25-vector.png",full_page=True)
        page.locator("#reset").click()
        page.locator("#err").click()
        page.locator("#method2").select_option("D")
        page.locator("#loaded").click()
        page.locator("#links").uncheck()
        page.set_viewport_size({"width":390,"height":844})
        page.wait_for_timeout(150)
        width = page.evaluate("document.documentElement.scrollWidth")
        assert width<=390
        page.screenshot(path=root/"FT25-phone.png",full_page=True)
        assert not errors and set(requests)=={"document"}
        result = dict(desktop=[1500,1000],mobile_width=width,network_requests=0,
                      document_loads=requests.count("document"),errors=errors,before=base,after=alt)
        (root/"viewer-qa.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
        print(result)
        browser.close()


if __name__=="__main__":
    check(Path(sys.argv[1]))
