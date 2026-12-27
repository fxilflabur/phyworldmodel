"""Single-card volume pilot. Independent cache generation is shared across all training jobs."""
import torch
from bodies10 import Mesh3,model_inputs,cases,STEPS
from dynamics10 import evolve
from material10 import VolumeTransformer
from train10 import prepare_cache,cache,benchmark10
from pilot7 import elapsed
from world4 import strict


def pilot(seed):
    strict()
    m=Mesh3("cuda")
    model=VolumeTransformer().cuda().requires_grad_(False).eval()
    d=cases(m,"dev",0,64)
    state=model_inputs(d)
    z=evolve(m,model_inputs(cases(m,"fit",128,16)),model)
    del z
    y,perf=elapsed(lambda:evolve(m,state,model))
    ref,cost=elapsed(lambda:evolve(m,state))
    gap,guard=elapsed(lambda:evolve(m,model_inputs(cases(m,"miss",0,64)),model))
    assert not gap["impulse"].any() and (gap["hit"]>STEPS).all()
    assert (ref["hit"]<=STEPS).all() and ref["overlap"].max()<.25 and (ref["first"]<=STEPS).any()
    print("CONTACT",m.n,m.e,m.nc,float(ref["overlap"].max()),int((ref["first"]<=STEPS).sum()),flush=True)
    logs=prepare_cache(m)
    mode=benchmark10(cache(logs,"dev"))
    return dict(status="PASS",n=64,nodes=m.n,bonds=m.e,cross=m.nc,train=mode,cache=logs,
                predicted=perf,reference=cost,miss=guard,overlap=float(ref["overlap"].max()),
                events=int((ref["first"]<=STEPS).sum()),work_units=3*64+9*64+3*2*512)
