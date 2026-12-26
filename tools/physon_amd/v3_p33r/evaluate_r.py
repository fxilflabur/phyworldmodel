"""Same-seed same-card scoring for two previously specified decisions."""
import numpy as np
import torch
import core32 as C
from model31 import TemporalAP
from heads32 import Elastic,Hazard
from spatial import Spatial,attach
from engine32 import user_inputs,Mode,forecast
from inspectx import timed
from run32 import configure
from advance import hybrid
from dynamicsb import run
from measurex import scene,truth
from inputs_r import source,FRESH
from panelr import receipt,check,load_cases

NAMES=("record19","A019","risk19","A032","hybrid32")


def load_models(s):
    assert s in FRESH
    q=receipt(s)
    def get(name,value):
        f=C.S/f"models/{name}_{s}.pt"
        assert value==C.digest(f)
        return C.pack(f)
    d=TemporalAP("D")
    d.load_state_dict(get("D",q["temporal"]["weights"]))
    weights=get("heads",q["heads"]["weights"])
    layers=[d]
    for k,v in (("elastic",Elastic()),("event",Hazard()),("A3",Spatial("A3"))):
        v.load_state_dict(weights[k])
        layers.append(v)
    f=C.S/f"models/settings_{s}.json"
    assert C.digest(f)==q["settings_sha"]
    cfg=C.read_json(f)
    assert cfg==q["calibration"]
    return tuple(z.requires_grad_(False).eval().cuda() for z in layers),cfg["settings"],cfg["release"]


def simulate(m,models,view,policy,beta,name,stop=256):
    if name.endswith("19"):
        method={"record19":"record","A019":"A0","risk19":"risk256"}[name]
        return run(m,models,view,policy,beta,method,stop=stop)
    if name=="A032":
        return forecast(m,models,*view,128,Mode(True),**policy,beta=beta,stop=stop)
    assert name=="hybrid32"
    return hybrid(m,models,*view,128,policy,beta,stop=stop)


@torch.no_grad()
def benchmark(seed):
    assert seed==101
    configure()
    start=C.now()
    m=attach(C.Mesh())
    models,p,beta=load_models(seed)
    d=source("dev")
    view={k:user_inputs(d,k) for k in (76,128)}
    ready=C.now()
    runs={}
    for name in NAMES:
        at=76 if name.endswith("19") else 128
        args=(m,models,view[at],p,beta,name)
        simulate(*args,stop=at+8)
        torch.cuda.reset_peak_memory_stats()
        a,perf=timed(lambda:simulate(*args))
        b,second=timed(lambda:simulate(*args))
        assert all(torch.equal(a[k],b[k]) for k in ("x","v","first"))
        if name=="risk19":
            assert int(a["reads"])==256*180*64
        if name in ("record19","A019","A032"):
            old=forecast(m,models,*view[at],at,Mode(name!="record19"),**p,beta=beta)
            assert all(torch.equal(a[k],old[k]) for k in ("x","v","first","cum"))
            del old
        stats=scene(m,a,d,at=at)
        assert np.isfinite(stats).all()
        runs[name]=dict(first=perf,second=second,exact=True)
        del a,b
    return dict(status="PASS",seed=seed,source="dev",work_units=64*len(NAMES)*2,ready_s=ready-start,
                elapsed_s=C.now()-start,paths=runs)


@torch.no_grad()
def score(seed):
    configure()
    start=C.now()
    q=check()
    m=attach(C.Mesh())
    models,p,beta=load_models(seed)
    groups=[]
    blocks=[]
    ready=C.now()
    order=list(NAMES if seed%2 else NAMES[::-1])
    warm_s=0.
    for batch in range(5):
        t=C.now()
        d=load_cases(batch)
        views={k:user_inputs(d,k) for k in (76,128)}
        ready_batch=C.now()
        if batch==0:
            for name in order:
                at=76 if name.endswith("19") else 128
                simulate(m,models,views[at],p,beta,name,stop=at+8)
            warm_s=C.now()-ready_batch
        values={"mode":d["mode"].cpu().numpy()}
        for at in (76,128):
            values[f"valid{at//4}"]=truth(d,at)[1].cpu().numpy()
        timing={}
        pivot=(batch+seed-101)%len(order)
        for name in order[pivot:]+order[:pivot]:
            at=76 if name.endswith("19") else 128
            torch.cuda.reset_peak_memory_stats()
            y,measure=timed(lambda:simulate(m,models,views[at],p,beta,name))
            t1=C.now()
            reads=int(y.get("reads",0))
            assert reads==(64*180*256 if name=="risk19" else 0)
            values[name]=scene(m,y,d,scale=None if name=="hybrid32" else p["scale"],at=at)
            measure.update(reads=reads,steps=256-at,score_s=C.now()-t1)
            timing[name]=measure
            del y
        blocks.append(values)
        groups.append(dict(offset=batch*64,load_s=ready_batch-t,elapsed_s=C.now()-t,paths=timing))
        print("GROUP",seed,batch,round(groups[-1]["elapsed_s"],2),flush=True)
        del views,d
    path=C.S/f"stats/repeat_{seed}.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream,**{k:np.concatenate([v[k] for v in blocks]) for k in blocks[0]})
    return dict(seed=seed,n=320,policy=p,heads=q["weights"][f"heads_{seed}.pt"],groups=groups,
                ready_s=ready-start,warm_s=warm_s,elapsed_s=C.now()-start,work_units=1600,
                scored_steps=320*(180*3+128*2),stats_sha=C.digest(path),panel=C.digest(C.RECORDS/"replica.json"))
