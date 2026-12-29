"""Check all 12 examples while disconnected."""
from pathlib import Path
import sys,json
from playwright.sync_api import sync_playwright


def test(folder):
    errors,requests = [],[]
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True,channel="chrome")
        tab = browser.new_page(viewport={"width":1600,"height":950},offline=True)
        tab.on("pageerror",lambda err:errors.append(str(err)))
        tab.on("request",lambda req:requests.append(req.resource_type))
        tab.goto((folder/"FT25M-bridge.html").resolve().as_uri())
        tab.wait_for_function("document.querySelector('#delta').innerText.length>0",timeout=10000)
        for group in ("trio","quad","long"):
            tab.locator("#mode").select_option(group)
            for i in range(4):
                tab.locator("#item").select_option(str(i))
                assert "0.00000000" in tab.locator("#delta").inner_text()
        tab.screenshot(path=folder/"FT25M-preview.png",full_page=True)
        tab.locator("#cut").check()
        tab.locator("#mid").uncheck()
        tab.locator("#hit").uncheck()
        tab.locator("#play").click()
        tab.wait_for_function("document.querySelector('#clock').innerText.includes('88')",timeout=3000)
        tab.locator("#play").click()
        tab.set_viewport_size({"width":390,"height":844})
        tab.wait_for_timeout(120)
        assert tab.evaluate("document.documentElement.scrollWidth")<=390
        assert not errors and requests==["document"],(errors,requests)
        report = dict(scenes=12,network_requests=0,desktop=1600,phone=390,errors=errors)
        (folder/"viewer-multi-qa.json").write_text(json.dumps(report,indent=2),encoding="utf8")
        print(report)
        browser.close()


if __name__=="__main__":
    test(Path(sys.argv[1]))
