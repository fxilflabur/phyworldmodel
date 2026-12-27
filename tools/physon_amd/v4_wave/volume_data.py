"""Produce the locked volumetric test panel. No learned predictors here."""
import torch
from gate32 import S,digest
from bodies10 import Mesh3,model_inputs,cases,STEPS
from dynamics10 import evolve
from pilot7 import elapsed
from world4 import strict
import core32 as C

VOLUMES=(("main",0),("main",64),("main",128),("main",192),("miss",0),("stress",0),("stress",64))


@torch.no_grad()
def scenes(index):
    from gatewave import sealed
    sealed()
    strict()
    g,i=VOLUMES[index]
    m=Mesh3("cuda")
    start=C.now()
    public=cases(m,g,i,64)
    y,t=elapsed(lambda:evolve(m,model_inputs(public)))
    if g=="miss":
        assert not y["impulse"].any() and (y["first"]>STEPS).all()
    else:
        assert (y["hit"]<=STEPS).all()
    refined,rtime=elapsed(lambda:evolve(m,model_inputs(public),factor=2))
    save=S/f"data/volume_{g}_{i:04d}.pt"
    result={k:y[k].cpu() for k in ("x","v","first","hit","impulse","overlap","energy","contact")}
    fine={k:refined[k].cpu() for k in ("x","v","first","hit","impulse","overlap","energy")}
    C.store(save,dict(initial={k:v.cpu() for k,v in public.items()},reference=result,fine=fine))
    layout=torch.bincount(public["layout"],minlength=6).tolist()
    return dict(index=index,group=g,offset=i,n=64,source=2026129700+{"main":3,"miss":4,"stress":5}[g],
                layout=layout,reference=t,refined=rtime,name=save.name,sha=digest(save),size=save.stat().st_size,
                events=int((y["first"]<=STEPS).sum()),contact=int((y["hit"]<=STEPS).sum()),
                overlap=float(y["overlap"].max()),work_units=64,seconds=C.now()-start)
