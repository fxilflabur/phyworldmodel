"""One pre-test interpolation of the support budget, no relaxation of physical constraints."""
from statistics import mean
import torch
from gate32 import W,R,read,digest,persist,success
from origin17 import strict,build,prior_view,packets
from select17 import DEVSEEDS,load,sheet,run17,force17,record
from policy17 import choose17,GRID17
from metrics17 import means

FINE=tuple((p,b,1.,0.) for p in (1.5,2.,2.5,3.) for b in (.70,.73,.76,.79))


@torch.no_grad()
def tune(i):
    strict()
    assert not (R/"lock.json").exists() and not (R/"panel.json").exists()
    d=sheet("cal")
    public=prior_view(d)
    out=[]
    for seed in DEVSEEDS:
        m,base,methods=build(seed)
        model=load(17,seed,"kv")
        for key in ("X","XB"):
            seq=packets(m,d,key=="XB")
            y=run17(m,base,methods["HR"],public,seq,"kv",model,FINE[i])
            result,names,_=force17(m,y,d)
            out.append(dict(seed=seed,mode=key,**means(result,names)))
            del y
    return dict(source="cal",index=i,configuration=FINE[i],rows=out,work_units=256)


def decision():
    success("budget",len(FINE))
    assert not (R/"lock.json").exists()
    strategy=read(R/"strategy.json")
    coarse=strategy["settings"]["17"]
    index=GRID17.index(tuple(coarse))
    rows=[read(R/f"budget/price17_{i}.json")["result"] for i in range(len(FINE))]+[record(17,index)]
    base=record(17,18)
    hr=record(17,19)
    # Same penalty terms as the first pass. Evaluate each arm without relying on grid length.
    scores=[]
    for j,r in enumerate(rows):
        _,loss=choose17([r,base,hr])
        n,d,c,_=loss[0]
        margins=[]
        for name,k,bar in (("force","drag255",.95),("support","lost255",1.05)):
            for mode in ("X","XB"):
                def avg(q):
                    return mean(z[k] for z in q["rows"] if z["mode"]==mode)
                margins.append(bar-avg(r)/avg(base))
        scores.append((n,d,-min(margins),c,j))
    chosen=min(scores)[-1]
    selected=(*FINE,tuple(coarse))[chosen]
    persist("price",dict(index=chosen,coarse=coarse,settings=selected,penalty=scores,reference=digest(R/"strategy.json"),
                         code=digest(W/"src/budget17.py"),split="cal"))
    print("BUDGET",selected,sorted(scores)[:4],flush=True)


if __name__=="__main__":
    decision()
