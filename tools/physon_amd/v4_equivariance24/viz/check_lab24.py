"""Drive the offline browser as a user, cross-checking every shown permutation against the GPU tensors."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
from build24 import HERE,MODES
sys.path.insert(0,str(HERE.parents[1]/"v4_analysis23"))
from browser_test import chromium,sync_playwright


def check(folder):
    failures=[]
    rowcount=0
    sizes=(1440,1200,1000,820,768,561,480,390,360,320)
    with sync_playwright() as p:
        b=chromium(p)
        page=b.new_page(viewport={"width":1440,"height":1050},offline=True,locale="zh-CN")
        page.set_default_timeout(6000)
        page.on("pageerror",lambda e:failures.append(str(e)))
        page.on("request",lambda r:failures.append(r.url[:80]) if r.url.startswith(("http:","https:")) else None)
        page.goto((folder/"FT24-lab.html").as_uri())
        page.wait_for_function("()=>!!window.lab24")
        status=lambda:page.evaluate("()=>lab24.status()")
        assert status()["stats"][1]["delta"]>.8 and status()["stats"][2]["delta"]==0
        page.screenshot(path=str(folder/"FT24-preview.png"),full_page=True)
        for name in MODES:
            with np.load(folder/"samples"/f"tracks_{name}.npz",allow_pickle=False) as raw:
                z=dict(raw)
            page.locator('[data-mode="'+name+'"]').click()
            for i in (0,1):
                page.locator('[data-twin="'+str(i)+'"]').click()
                s=status()
                assert s["twin"]==i and s["mode"]==name
                peer=s["peer"]
                ranking=z[peer+"_prob"][i].astype(float)
                when=z[peer+"_first"][i]
                ids=z["b"]<int(z["bound"])
                cases=page.evaluate("""()=>Array.from(document.getElementById('orders').options,option=>{
                    const select=document.getElementById('orders');select.value=option.value;
                    select.dispatchEvent(new Event('change'));return lab24.status()
                })""")
                assert len(cases)==len(z["orders"])
                for j,w in enumerate(cases):
                    m=w["stats"][1]
                    assert w["order"]==z["orders"][j].tolist()
                    assert m["events"]==int((when[j,ids]!=when[0,ids]).sum())
                    np.testing.assert_allclose(m["delta"],np.abs(ranking[j]-ranking[0]).max(),rtol=0,atol=1.e-15)
                    assert w["stats"][2]["delta"]==w["stats"][2]["events"]==w["stats"][2]["motion"]==0
                    rowcount+=1
            page.locator("#reset").click()
            assert status()["index"]==0
            page.locator("#next").click()
            assert status()["index"]==1
            page.locator("#worst").click()
            if name=="long":
                assert status()["index"]==22 and status()["stats"][1]["events"]==13
                page.evaluate("()=>lab24.position(39,-.47,.32,1)")
                page.screenshot(path=str(folder/"FT24-long.png"),full_page=True)
            for c in ("set","refined"):
                page.select_option("#method",c)
                assert status()["method"]==c
            for v in ("solid","core","glass"):
                page.select_option("#cut",v)
            if name=="base":
                for c in ("raw","slot","sorted"):
                    page.select_option("#peer",c)
                    assert status()["peer"]==c
        assert rowcount==120
        page.click("[data-s='20']")
        assert status()["frame"]==20
        page.click("#play")
        page.wait_for_function("()=>lab24.status().frame>=22")
        page.click("#play")
        assert not status()["playing"]
        f=status()["frame"]
        page.locator("body").press("ArrowRight")
        assert status()["frame"]==f+1
        page.click("#home")
        pos=page.locator("#plot1").bounding_box()
        x,y=pos["x"]+.52*pos["width"],pos["y"]+.52*pos["height"]
        page.mouse.move(x,y)
        page.mouse.down()
        page.mouse.move(x+27,y-13,steps=3)
        page.mouse.up()
        assert status()["yaw"]!=-.47
        page.mouse.wheel(0,-140)
        page.wait_for_function("()=>lab24.status().zoom>1")
        page.click("#home")
        assert status()["yaw"]==-.47 and status()["zoom"]==1
        # Use a real projected inner node. It must be selectable in any synchronized pane.
        page.evaluate("()=>lab24.show('long',1)")
        pos=page.locator("#plot1").bounding_box()
        x,y=page.evaluate("()=>tracks[1].points[spec.core[0]].slice(0,2)")
        page.mouse.click(pos["x"]+x,pos["y"]+y)
        assert status()["point"]==0
        page.click("#autoPoint")
        assert status()["point"]==5
        for w in sizes:
            page.set_viewport_size({"width":w,"height":950})
            for mode in ("long","tie"):
                page.evaluate("v=>lab24.show(v,1)",mode)
                if mode=="long" and w==390: page.screenshot(path=str(folder/"FT24-phone.png"),full_page=True)
                too_wide=page.evaluate("()=>document.documentElement.scrollWidth-innerWidth")
                assert too_wide<=1,(mode,w,too_wide)
                pixels=page.evaluate("""()=>Array.from(document.querySelectorAll('canvas')).filter(c=>c.clientWidth>0).map(c=>{
                  const v=c.getContext('2d').getImageData(0,0,c.width,c.height).data;let n=0;
                  for(let j=3;j<v.length;j+=4)if(v[j]>140)n++;return n})""")
                assert len(pixels)==(2 if w<=800 else 3) and min(pixels)>300,(mode,w,pixels)
                if w<=800:
                    page.click("#refToggle")
                    assert page.locator("#plot0").is_visible()
                    page.click("#refToggle")
        assert not failures,failures
        b.close()
    result=dict(offline=True,widths=list(sizes),orders=rowcount,errors=failures,
                actions=["point","rotate","zoom","play","step","switch","relabel","mobile"])
    (folder/"view-check.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8",newline="\n")
    print("PASS",result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    check(p.parse_args().folder.resolve())
