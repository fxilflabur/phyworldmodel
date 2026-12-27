"""Compare identical non-test forward workloads in order, using synchronized GPU timings."""
import torch
from statistics import median
from gate32 import R,read
from parents20 import solid,timed
from learn20 import load
from families20 import geometry,family,probe_images
from grid19 import observe
from interior19 import estimate
from pack20 import BRANCHES,hypotheses,combined,sequential


def compare(part,index):
    assert part=="B" and 0<=index<4
    opt=read(R/"optics.json")
    m,rig,cut=geometry(index)
    d=family(m,"B","dev",index)
    p=d["prior"]
    base=solid(101)
    images=probe_images(rig,d,"B","dev",index)
    signal=observe(m,rig,p,base,images,True)
    full=observe(m,rig,p,base,images,False)
    assert torch.equal(signal,full)
    z=estimate(m,load("B",101),signal,p,opt["prior"],opt["decode"])
    variants=hypotheses(m,p,z,opt)
    logs=[]
    for j,k in enumerate(("strike","notch","side","twist","cycle")):
        flags={}
        results={}
        info={}
        for mode in (("parallel","serial") if (j+index)%2 else ("serial","parallel")):
            f=combined if mode=="parallel" else sequential
            results[mode],info[mode]=timed(lambda:f(m,cut,p,variants,base,k,BRANCHES),192)
        for name in BRANCHES:
            l,r=[results[method][name] for method in ("parallel","serial")]
            assert all(t["finite"] and not t["violations"].any() for t in (l,r))
            flags[name]={key:torch.equal(l[key],r[key]) for key in ("x","v","first","energy","contact","hit",
                       "impulse","work","jumps","correction","overlap")}
            if "pair" in r:
                flags[name].update(pair=torch.equal(l["pair"],r["pair"]),loss=torch.equal(l["loss"],r["loss"]))
        logs.append(dict(control=k,values=flags,**info))
        del results
    slow=sum(x["serial"]["seconds"] for x in logs)
    fast=sum(x["parallel"]["seconds"] for x in logs)
    ok=all(v for a in logs for mode in a["values"].values() for v in mode.values())
    return dict(index=index,source="dev",nominal_equal=True,rows=logs,old=slow,packed=fast,equal=ok,work_units=192*2*len(logs))


def choose():
    from gate32 import success,persist
    success("packing",4)
    rows=[read(R/f"packing/profileB_{i}.json")["result"] for i in range(4)]
    equal=all(v["equal"] for v in rows)
    ratio=sum(v["packed"] for v in rows)/sum(v["old"] for v in rows)
    print("PACK",equal,ratio,flush=True)
    persist("packing",dict(source="dev",nominal=True,matched=equal,ratio=ratio,enable=equal and ratio<.98))


if __name__=="__main__":
    choose()
