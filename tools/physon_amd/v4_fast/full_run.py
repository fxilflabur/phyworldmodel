"""Isolate the four kernel fusions and require identical complete trajectories on development sources."""
import torch
from gate32 import read,R,digest
from fast_impl import create
from world4 import forecast
from load4 import timed,inputs,exact
from compare_fast import settings


def same(x,y):
    equality={k:bool(torch.equal(x[k],y[k])) for k in ("x","v","first","cum","residual","violations")}
    return dict(all=all(equality.values()),fields=equality,max_x=float((x["x"]-y["x"]).abs().max()),
                max_v=float((x["v"]-y["v"]).abs().max()),changed_first=int((x["first"]!=y["first"]).sum()),
                changed_live=int(((x["first"]<=256)!=(y["first"]<=256)).sum()))


@torch.no_grad()
def test(name,seed,m,net,d):
    q=read(R/"ops/probeOps_101.json")["result"]
    candidates={k:r["selected"] for k,r in q["results"].items()}
    assert all(v!="eager" for v in candidates.values())
    configs={"standard":{},**{k:{k:v} for k,v in candidates.items()},"combined":candidates}
    methods={k:net if not val else create(net,val) for k,val in configs.items()}
    results={}
    for at in (76,128):
        view=inputs(d,at)
        limit=settings(seed,at)["limit"]
        stats={}
        ref=None
        for label,model in methods.items():
            warm=forecast(m,model,*view,at,limit=limit,stop=at+8)
            del warm
            y,perf=timed(lambda:forecast(m,model,*view,at,limit=limit))
            if label=="standard":
                ref=y
            match=same(ref,y)
            stats[label]=dict(exact=match,perf=perf)
            print("TRAJECTORY",at,label,round(perf["seconds"],4),match["all"],
                  match["max_x"],match["changed_first"],flush=True)
            del y
        results[str(at)]=stats
        del ref
    approved=all(v["exact"]["all"] for group in results.values() for v in group.values())
    faster=all(group["combined"]["perf"]["seconds"]<group["standard"]["perf"]["seconds"] for group in results.values())
    return dict(role="dev",seed=seed,selected=candidates,results=results,approved=approved,faster=faster,work_units=64*2*len(configs))
